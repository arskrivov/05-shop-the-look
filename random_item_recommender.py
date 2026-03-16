import argparse
import json
from typing import Dict
import random
import pin_util


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input_file', required=True, help='Input catalog json file.')
    parser.add_argument('--output_html', required=True, help='Output html file.')
    parser.add_argument('--num_items', type=int, default=10, help='Number of items to show.')
    return parser.parse_args()


def read_catalog(catalog: str) -> Dict[str, str]:
    with open(catalog, 'r') as f:
        data = f.read()
    return json.loads(data)


def dump_html(subset, output_html: str) -> None:
    with open(output_html, 'w') as f:
        f.write('<HTML>\n')
        f.write('<TABLE><tr><th>Key</th><th>Category</th><th>Image</th></tr>\n')
        for item in subset:
            key, category = item
            url = pin_util.key_to_url(key)
            img_url = '<img src="%s">' % url
            f.write('<tr><td>%s</td><td>%s</td><td>%s</td></tr>\n' % (key, category, img_url))
        f.write('</TABLE></HTML>')


def main(args):
    catalog = read_catalog(args.input_file)
    catalog = list(catalog.items())
    random.shuffle(catalog)
    dump_html(catalog[:args.num_items], args.output_html)


if __name__ == '__main__':
    main(parse_args())
