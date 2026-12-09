import os
import re
import torch
import tiktoken

from datasets import concatenate_datasets, load_dataset, load_from_disk


LANGS = "BG|CS|DA|DE|EL|EN|ES|ET|FI|FR|GA|HU|IT|LT|LV|MT|NL|PL|PT|RO|SK|SL|SV"
TAG = re.compile(rf"\s*\((?:{LANGS})\)\s*")

enc = tiktoken.get_encoding("r50k_base")
assert enc.decode(enc.encode("hello world")) == "hello world"

path = os.path.join('.', 'data', 'europarl', 'processed')

BATCH_SIZE = 32
LENGTH_CAP = 128


def preprocess_dataset(ds, src, tgt):
    # Remap tags, clean country codes, tokenize sentences. Filter out empty and long sentences.
    ds = ds.map(lambda j: {
        'src': enc.encode(TAG.sub(' ', j['translation'][src]).strip()),
        'tgt': [enc.eot_token] + enc.encode(TAG.sub(' ', j['translation'][tgt]).strip()) + [enc.eot_token]
    }, remove_columns=ds.column_names)

    ds = ds.filter(lambda k: ((len(k['src']) > 0 and len(k['src']) <= LENGTH_CAP) and
                              (len(k['tgt']) > 2 and len(k['tgt']) <= LENGTH_CAP + 2)))

    return ds

def collate_fn(data):
    src, tgt = zip(*((el['src'], el['tgt']) for el in data))

    max_src = max([ len(s) for s in src ])
    max_tgt = max([ len(t) for t in tgt ])

    src = torch.tensor([ s + [-1]*(max_src - len(s)) for s in src ], dtype=torch.int64)
    tgt = torch.tensor([ t + [-1]*(max_tgt - len(t)) for t in tgt ], dtype=torch.int64)

    src_mask = src != -1
    tgt_mask = tgt != -1

    src[~src_mask] = enc.eot_token
    tgt[~tgt_mask] = enc.eot_token

    return src, src_mask, tgt, tgt_mask


try:
    fi = load_from_disk(os.path.join(path, 'finnish'))
    fr = load_from_disk(os.path.join(path, 'french'))
    it = load_from_disk(os.path.join(path, 'italian'))
except:
    de_fi = load_dataset("Helsinki-NLP/europarl", "de-fi", split="train")
    de_fr = load_dataset("Helsinki-NLP/europarl", "de-fr", split="train")
    de_it = load_dataset("Helsinki-NLP/europarl", "de-it", split="train")

    preprocess_dataset(de_fi, 'fi', 'de').train_test_split(0.1).save_to_disk(os.path.join(path, 'finnish'))
    preprocess_dataset(de_fr, 'fr', 'de').train_test_split(0.1).save_to_disk(os.path.join(path, 'french'))
    preprocess_dataset(de_it, 'it', 'de').train_test_split(0.1).save_to_disk(os.path.join(path, 'italian'))

    fi = load_from_disk(os.path.join(path, 'finnish'))
    fr = load_from_disk(os.path.join(path, 'french'))
    it = load_from_disk(os.path.join(path, 'italian'))

train_fi = torch.utils.data.DataLoader(fi['train'], batch_size=BATCH_SIZE, shuffle=True)
train_fr = torch.utils.data.DataLoader(fr['train'], batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
train_it = torch.utils.data.DataLoader(it['train'], batch_size=BATCH_SIZE, shuffle=True)

test_fi = torch.utils.data.DataLoader(fi['test'], batch_size=BATCH_SIZE, shuffle=False)
test_fr = torch.utils.data.DataLoader(fr['test'], batch_size=BATCH_SIZE, shuffle=False)
test_it = torch.utils.data.DataLoader(it['test'], batch_size=BATCH_SIZE, shuffle=False)

if __name__ == "__main__":
    dataiter = iter(train_fr)
    print(next(dataiter))
