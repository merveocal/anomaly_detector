"""
main.py - Uygulama başlangıç noktası
"""

import sys
import os

# Proje dizinini path'e ekle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ui import main

if __name__ == "__main__":
    main()
