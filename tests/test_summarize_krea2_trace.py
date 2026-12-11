import importlib.util
from pathlib import Path
import sqlite3
import unittest


path = Path(__file__).resolve().parents[1] / "tools" / "summarize_krea2_trace.py"
spec = importlib.util.spec_from_file_location("summarize_krea2_trace", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class TraceSummaryTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.executescript("""
        CREATE TABLE StringIds(id, value);
        INSERT INTO StringIds VALUES (1,'cudaLaunchKernel'), (2,'cudaStreamSynchronize'),
            (3,'kernel'), (4,'SLRD/final/attention/block_23');
        CREATE TABLE NVTX_EVENTS(start,end,globalTid,text,textId);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start,correlationId,nameId,globalTid);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(globalPid,correlationId,deviceId,shortName,
            demangledName,gridX,gridY,gridZ,blockX,blockY,blockZ,registersPerThread,start,end);
        """)
        self.pid = 1 << 24
        self.tid = self.pid + 7

    def span(self, a, b, name=None, key=None):
        self.db.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?)", (a,b,self.tid,name,key))

    def api(self, ts, cid, name=1):
        self.db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?)", (ts,cid,name,self.tid))

    def kernel(self, cid, a, b, device=0, pid=None):
        self.db.execute("INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (self.pid if pid is None else pid,cid,device,3,3,1,1,1,32,1,1,16,a,b))

    def test_native_entries_are_counted_per_prediction(self):
        for start in (0, 100, 200):
            self.span(start, start + 80, "SLRD/planner/model_prediction")
        self.span(5, 35, "Krea2/native_forward")
        self.span(40, 70, "Krea2/native_forward")
        self.span(110, 150, "Krea2/native_forward")
        self.span(300, 330, "Krea2/native_forward")  # outside any prediction
        self.api(12, 1)
        self.kernel(1, 200, 300)
        result = module.summarize(self.db)
        self.assertEqual(result["native_forward_markers"], [
            {"stage": "planner", "markers": 3, "predictions_by_marker_count": {0: 1, 1: 1, 2: 1}}
        ])

    def test_overlap_block_and_empty_ranges(self):
        self.span(0,100,"SLRD/final/model_prediction")
        self.span(10,50,key=4)
        self.span(20,40,"CK/Sol/eigh")
        self.span(60,80,"Krea2/mlp_down")
        self.span(90,99,"Krea2/host_only")
        self.span(110,120,"SLRD/planner/model_prediction")
        self.api(12,1)
        self.api(25,2)
        self.api(30,99,2)
        self.api(65,3)
        self.api(66,4)  # runtime launch without a kernel row
        self.api(105,5)  # outside all roots
        self.kernel(1,100,200)
        self.kernel(2,150,250)
        self.kernel(2,160,170)  # multiple kernels from one launch
        self.kernel(3,240,300)
        self.kernel(3,240,300,device=1)
        self.kernel(5,300,400)
        self.kernel(1,300,400,pid=2<<24)  # correlation ID reused by a different process
        result = module.summarize(self.db)
        stages = {r['stage']:r for r in result['stages']}
        self.assertEqual(stages['planner']['runtime_launch_apis'],0)
        self.assertEqual(stages['final']['runtime_launch_apis'],4)
        self.assertEqual(stages['final']['matched_runtime_launch_apis'],3)
        gpu = {r['device']:r for r in result['stage_gpu']}
        self.assertAlmostEqual(gpu[0]['kernel_ms'],270/1e6)
        self.assertAlmostEqual(gpu[0]['gpu_busy_ms'],200/1e6)
        self.assertAlmostEqual(gpu[1]['gpu_busy_ms'],60/1e6)
        block = next(r for r in result['block_gpu'] if r['block']==23)
        self.assertAlmostEqual(block['gpu_busy_ms'],150/1e6)
        self.assertEqual(result['unattributed_kernels_in_export'],2)
        ranges = {r['scope']:r for r in result['ranges']}
        self.assertEqual(ranges['Krea2/host_only']['calls'],1)
        self.assertEqual(ranges['CK/Sol/eigh']['sync_apis'],1)
        self.assertEqual(ranges['SLRD/final/attention/block']['calls'],1)
        self.assertTrue(any(r['block'] is None for r in result['block_gpu']))

    def test_crossing_ranges_rejected(self):
        self.span(0,100,"SLRD/final/model_prediction")
        self.span(10,60,"Krea2/qk_norm")
        self.span(50,90,"Krea2/rope_and_gqa")
        with self.assertRaisesRegex(ValueError,"overlapping NVTX"):
            module.summarize(self.db)

    def test_duplicate_runtime_launch_rejected(self):
        self.span(0,100,"SLRD/final/model_prediction")
        self.api(10,1)
        self.api(20,1)
        with self.assertRaisesRegex(ValueError,"duplicate launch"):
            module.summarize(self.db)


if __name__ == "__main__":
    unittest.main()
