import os

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
# repo layout: student_resource/code/business_entity_resolution/src -> student_resource
ROOT = os.environ.get("ER_ROOT") or os.path.abspath(os.path.join(SRC_DIR, "..", "..", ".."))
DATA_DIR = os.environ.get("ER_DATA_DIR") or os.path.join(ROOT, "dataset")
WORK_DIR = os.environ.get("ER_WORK_DIR") or os.path.join(ROOT, "work")
OUT_DIR = os.environ.get("ER_OUT_DIR") or os.path.join(ROOT, "output")
