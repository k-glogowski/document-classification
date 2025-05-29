import argparse
import os
import random

import pandas as pd
from tqdm import tqdm

from pdf_generator.type_a_generator.invoice_typ_a_generator import (
    generate_invoice_type_a,
)
from pdf_generator.type_b_generator.invoice_type_b_generator import (
    generate_invoice_type_b,
)
from pdf_generator.type_c_generator.invoice_type_c_generator import (
    generate_invoice_type_c,
)
from pdf_generator.type_d_generator.invoice_type_d_generator import (
    generate_invoice_type_d,
)


def __add_metadata(
    file_name: str, label: int, labels: dict[str, list[str | int]]
) -> None:
    labels["path"].append(file_name)
    labels["label"].append(label)


parser = argparse.ArgumentParser(description="Greet a user.")
parser.add_argument(
    "-n", type=int, help="Number of documents to generate.", required=False
)
parser.add_argument(
    "-p",
    type=str,
    help="Path to the directory, where documents will be generated.",
    required=False,
)

if __name__ == "__main__":
    args = parser.parse_args()
    n = args.n if args.n else 1
    path = (
        args.p
        if args.p
        else "C:/Users/k1glo/Desktop/ai-ml/projekt_koncowy"
    )
    os.makedirs(path, exist_ok=True)

    metadata = {"path": [], "label": []}

    for i in tqdm(range(n)):
        random_choice = random.randint(0, 3)

        if random_choice == 0:
            invoice_name = f"invoice_{i}_type_0.pdf"
            invoice_path = os.path.abspath(os.path.join(path, invoice_name))
            __add_metadata(invoice_path, 0, metadata)
            generate_invoice_type_a(os.path.join(path, invoice_name))
        elif random_choice == 1:
            invoice_name = f"invoice_{i}_type_1.pdf"
            invoice_path = os.path.abspath(os.path.join(path, invoice_name))
            __add_metadata(invoice_path, 1, metadata)
            generate_invoice_type_b(os.path.join(path, invoice_name))
        elif random_choice == 2:
            invoice_name = f"invoice_{i}_type_2.pdf"
            invoice_path = os.path.abspath(os.path.join(path, invoice_name))
            __add_metadata(invoice_path, 2, metadata)
            generate_invoice_type_c(os.path.join(path, invoice_name))
        else:
            invoice_name = f"invoice_{i}_type_3.pdf"
            invoice_path = os.path.abspath(os.path.join(path, invoice_name))
            __add_metadata(invoice_path, 3, metadata)
            generate_invoice_type_d(os.path.join(path, invoice_name))

        metadata_df = pd.DataFrame(metadata)
        metadata_df.to_csv(os.path.join(path, "metadata.csv"), index=False)
