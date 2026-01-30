"""
Run All IOI Experiments

This script runs all three experiments in sequence:
1. GPT-2 Small IOI Circuit Analysis
2. Pythia-410m Circuit Comparison
3. Activation Steering

"""

import subprocess
import sys
from pathlib import Path

def run_experiment(script_name, step_num):
    """
    Run a single experiment script.
    """
    print("\n" + "="*70)
    print(f"STEP {step_num}: Running {script_name}")
    print("="*70 + "\n")
    
    script_path = Path("experiments") / script_name
    
    if not script_path.exists():
        print(f"Error: {script_path} not found!")
        return False
    
    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            check=True,
            capture_output=False,
        )
        print(f"\n✓ Step {step_num} completed successfully!")
        return True
    except subprocess.CalledProcessError as e:
        print(f"\n✗ Step {step_num} failed with error code {e.returncode}")
        return False
    except KeyboardInterrupt:
        print(f"\n⚠ Step {step_num} interrupted by user")
        return False


def main():
    """
    Execution pipeline for IOI circuit research.

    """
    print("="*70)
    print("NEURAL CIRCUIT DISCOVERY & STEERING: Full Experiment Suite")
    print("="*70)
    print("\nExecuting research pipeline:")
    print("  1. GPT-2 Small IOI Circuit Analysis (Reproduction)")
    print("  2. Pythia-410m Circuit Comparison (Generalization)")
    print("  3. Activation Steering (Causal Control)")
    print("\nEstimated time: 10-20 minutes on modern GPUs")
    print("="*70)
    
    experiments = [
        ("gpt2.py", 1),
        ("pythia.py", 2),
        ("steer.py", 3),
    ]
    
    results = []
    
    for script, step in experiments:
        success = run_experiment(script, step)
        results.append((step, success))
        
        if not success:
            print("\n" + "!"*70)
            print("Experiment failed. Stopping sequence.")
            print("!"*70)
            break
    
    # Summary
    print("\n" + "="*70)
    print("EXPERIMENT SUMMARY")
    print("="*70)
    
    for step, success in results:
        status = "✓ PASSED" if success else "✗ FAILED"
        print(f"Step {step}: {status}")
    
    all_passed = all(success for _, success in results)
    
    if all_passed:
        print("\n" + "="*70)
        print("🎉 ALL EXPERIMENTS COMPLETED SUCCESSFULLY!")
        print("="*70)
        print("\nResults saved to:")
        print("  - results/gpt2_patching_results.json")
        print("  - results/pythia_patching_results.json")
        print("  - visualizations/*.html")
        print("\nView visualizations by opening the HTML files in a browser.")
    else:
        print("\n" + "="*70)
        print("⚠ SOME EXPERIMENTS DID NOT COMPLETE")
        print("="*70)
        print("\nCheck the error messages above for details.")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
