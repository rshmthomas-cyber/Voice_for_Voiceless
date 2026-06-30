"""
Test Script for Child Distress Detection System
This script verifies that all dependencies are installed correctly
and the environment is set up properly.
"""

import sys
import importlib
from typing import Tuple

def test_import(module_name: str, package_name: str = None) -> Tuple[bool, str]:
    """
    Test if a module can be imported.
    
    Args:
        module_name: Name of the module to import
        package_name: Display name (if different from module_name)
    
    Returns:
        Tuple of (success: bool, message: str)
    """
    if package_name is None:
        package_name = module_name
    
    try:
        module = importlib.import_module(module_name)
        version = getattr(module, '__version__', 'unknown')
        return True, f"✓ {package_name} ({version})"
    except ImportError as e:
        return False, f"✗ {package_name} - NOT INSTALLED ({str(e)})"
    except Exception as e:
        return False, f"✗ {package_name} - ERROR ({str(e)})"

def main():
    """Run all tests and display results."""
    print("=" * 70)
    print("Child Distress Detection System - Environment Test")
    print("=" * 70)
    print()
    
    # Python version check
    print(f"Python Version: {sys.version}")
    print()
    
    # Required packages
    packages = [
        ('streamlit', 'Streamlit'),
        ('tensorflow', 'TensorFlow'),
        ('cv2', 'OpenCV'),
        ('numpy', 'NumPy'),
        ('librosa', 'Librosa'),
        ('requests', 'Requests'),
        ('plotly', 'Plotly'),
        ('pandas', 'Pandas'),
        ('PIL', 'Pillow'),
        ('sklearn', 'Scikit-learn')
    ]
    
    print("Checking Required Packages:")
    print("-" * 70)
    
    all_success = True
    for module_name, display_name in packages:
        success, message = test_import(module_name, display_name)
        print(message)
        if not success:
            all_success = False
    
    print()
    print("=" * 70)
    
    if all_success:
        print("✓ All dependencies installed successfully!")
        print()
        print("Next Steps:")
        print("1. Place your trained models in the 'models/' directory")
        print("2. Run the application: streamlit run app.py")
        print("3. Open http://localhost:8501 in your browser")
    else:
        print("✗ Some dependencies are missing!")
        print()
        print("To install missing packages, run:")
        print("pip install -r requirements.txt")
    
    print("=" * 70)
    
    # Additional system checks
    print()
    print("System Information:")
    print("-" * 70)
    
    # Check TensorFlow GPU availability
    try:
        import tensorflow as tf
        print(f"TensorFlow Version: {tf.__version__}")
        print(f"GPU Available: {len(tf.config.list_physical_devices('GPU')) > 0}")
        if len(tf.config.list_physical_devices('GPU')) > 0:
            print(f"GPU Devices: {tf.config.list_physical_devices('GPU')}")
    except Exception as e:
        print(f"TensorFlow check failed: {e}")
    
    print()
    
    # Check OpenCV
    try:
        import cv2
        print(f"OpenCV Version: {cv2.__version__}")
        print(f"OpenCV Build Information Available: {cv2.getBuildInformation() is not None}")
    except Exception as e:
        print(f"OpenCV check failed: {e}")
    
    print("=" * 70)

if __name__ == "__main__":
    main()
