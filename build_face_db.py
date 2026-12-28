"""Build the face embedding DB from a folder of  <person_name>/<photos>.

    python build_face_db.py faces/            # -> face_db/face_db.pt + face_db/name_map.npy

Only add photos of people who have agreed to be in the database (see README, Ethics).
"""
import argparse
from pathlib import Path

from add_to_db import add_to_db
from get_models_transforms import get_face_rec_model

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("faces_dir", help="folder containing one sub-folder of photos per person")
    p.add_argument("--out-dir", default="face_db")
    args = p.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    add_to_db(Path(args.faces_dir), out / "face_db.pt", out / "name_map.npy", get_face_rec_model())
