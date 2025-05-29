import argparse
import os
import shutil
from pathlib import Path

import pymupdf
from tqdm import tqdm

parser = argparse.ArgumentParser(description="Greet a user.")
parser.add_argument(
    "-p", type=str, help="Path to the directory with pdfs.", required=False
)
parser.add_argument(
    "-d",
    type=str,
    help="Path to the directory, where jpgs will be generated.",
    required=False,
)
parser.add_argument(
    "-r", type=int, help="Resolution of the generated jpgs", required=False
)

if __name__ == "__main__":
    args = parser.parse_args()
    pdfs_path = Path(args.p if args.p else "resources/pdf/generated")
    jpgs_path = Path(args.d if args.d else "resources/jpg/generated")
    resolution = args.r

    os.makedirs(jpgs_path, exist_ok=True)

    for pdf_file_path in tqdm(pdfs_path.glob("*.pdf")):
        if pdf_file_path.is_file():
            pdf_name = pdf_file_path.stem
            os.makedirs(jpgs_path / pdf_name)

            pdf = pymupdf.open(pdf_file_path)

            for i in range(len(pdf)):
                page = pdf.load_page(i)
                pix = page.get_pixmap(dpi=resolution)
                pix.save(jpgs_path / pdf_name / f"{pdf_name}_{i}.jpg")

    for csv_file in tqdm(pdfs_path.glob("*.csv")):
        if csv_file.is_file():
            shutil.copy(csv_file, jpgs_path)
