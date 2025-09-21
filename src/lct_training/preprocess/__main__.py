import argparse
from .html import strip_html


class PreprocessParams(argparse.Namespace):
    in_db: str
    in_collection: str

    out_db: str
    out_collection: str

    tmp_db: str
    tmp_collection: str

    out_drop: bool


parser = argparse.ArgumentParser()
parser.add_argument("--in_db", type=str, default="raw")
parser.add_argument("--in_collection", type=str, default="banki.ru")
parser.add_argument("--out_db", type=str, default="clean")
parser.add_argument("--out_collection", type=str, default="texts")
parser.add_argument("--out_drop", action="store_true")
parser.add_argument("--tmp_db", type=str, default="tmp")
parser.add_argument("--tmp_collection", type=str, default="tmp")
args = PreprocessParams()
parser.parse_args(namespace=args)
