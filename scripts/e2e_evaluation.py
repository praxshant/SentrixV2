import os
import sys
import time
import json
import csv
import cv2

# Ensure we are in EVAL_MODE before importing anything else
os.environ["SENTRIX_EVAL_MODE"] = "1"

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.instrumentation import init_eval_logger
import core.engine_instance as engine_instance
import db.database as database

class MockCameraManager:
    def __init__(self):
        self.frames = []
    def get_all_frames(self):
        return self.frames
    def release_all(self):
        pass

def run_evaluation(dataset_dir="data/SENTRIX-EVAL/images"):
    # ── MUST be first: opens log file before any engine emits instrumentation ─
    init_eval_logger()
    os.makedirs("evaluation/results", exist_ok=True)
    out_csv_path = "evaluation/results/predictions.csv"

    print(f"[Harness] Starting evaluation harness...")
    
    with open(out_csv_path, "w", newline='') as out_csv:
        writer = csv.writer(out_csv)
        writer.writerow([
            "timestamp", "sample_id", "ground_truth", "vision_score", "audio_score", 
            "behaviour_score", "identity_score", "reid_score", "weapon_score", 
            "fire_score", "fusion_score", "ema_score", "tci_level", "final_decision", "latency"
        ])

        database.init_db()
        engine_instance.initialize_all()
        sys_engine = engine_instance.get_system_engine()
        
        # Inject MockCameraManager
        mock_cm = MockCameraManager()
        sys_engine.camera_manager = mock_cm
        
        if not os.path.exists(dataset_dir):
            print(f"[Harness] Dataset directory {dataset_dir} not found. Running empty loop to initialize logs.")
            # We will just write a dummy row and exit
        else:
            files = [f for f in os.listdir(dataset_dir) if f.endswith((".jpg", ".png"))]
            for filename in files:
                frame = cv2.imread(os.path.join(dataset_dir, filename))
                if frame is None:
                    continue
                    
                sample_id = filename
                ground_truth = "unknown" 
                
                mock_cm.frames = [frame]
                
                start_t = time.time()
                # Ensure ML runs
                sys_engine._frame_count = sys_engine.inference_skip - 1 
                _ = sys_engine.process()
                latency = time.time() - start_t
                
                from core.state import state
                s = state.get()
                scores = s.get("scores", {})
                
                writer.writerow([
                    time.time(),
                    sample_id,
                    ground_truth,
                    scores.get("vision", 0.0),
                    scores.get("audio", 0.0),
                    scores.get("behaviour", 0.0),
                    scores.get("identity", 0.0),
                    0.0,  # reid score not explicitly tracked in TCI scores dict yet
                    scores.get("weapon", 0.0),
                    scores.get("fire", 0.0),
                    s.get("tci", 0.0),
                    s.get("tci", 0.0), # Assuming tci in state is the smoothed EMA tci
                    s.get("level", 1),
                    s.get("status", "NORMAL"),
                    latency
                ])

        sys_engine.shutdown()
        
    print(f"[Harness] Evaluation complete. Results in {out_csv_path}")
    if os.path.exists("evaluation/results/instrumentation.log"):
        print(f"[Harness] Instrumentation logs saved to evaluation/results/instrumentation.log")

if __name__ == "__main__":
    run_evaluation()
