import os
import re
import math
import torch
import tiktoken
import numpy as np

from random import shuffle
from datasets import concatenate_datasets, load_dataset, load_from_disk

from torch.utils.data import Sampler


LANGS = "BG|CS|DA|DE|EL|EN|ES|ET|FI|FR|GA|HU|IT|LT|LV|MT|NL|PL|PT|RO|SK|SL|SV"
TAG = re.compile(rf"\s*\((?:{LANGS})\)\s*")

enc = tiktoken.get_encoding("r50k_base")
assert enc.decode(enc.encode("hello world")) == "hello world"

path = os.path.join('.', 'data', 'europarl', 'processed')

BUCKET_SIZE = 100000
BATCH_SIZE = 4096
LENGTH_CAP = 128
assert LENGTH_CAP < BATCH_SIZE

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


class BucketSampler(Sampler):
    def __init__(self, data, bucket_size, batch_size, shuffle=True):
        super().__init__()

        self.shuffle = shuffle

        lengths = [ max(len(sample['src']), len(sample['tgt']) - 1) for sample in data ]
        self.num_buckets = len(data) // bucket_size
        bins = np.quantile(lengths, np.linspace(0, 1, self.num_buckets + 1))
        bins[0] = -np.inf
        bucket_indices = np.digitize(lengths, bins=bins, right=True)

        self.buckets = [ np.where(bucket_indices == n)[0] for n in range(1, self.num_buckets + 1) ]

        lengths_per_batch = bins[1:]
        samples_per_batch = np.clip(batch_size // lengths_per_batch, a_min=1, a_max=None)
        self.batches_per_bucket = np.ceil(np.array([ len(bucket) for bucket in self.buckets ]) / samples_per_batch)

    def __len__(self):
        return self.batches_per_bucket.sum().astype(int)

    def __iter__(self):
        batches = []
        for idx in range(self.num_buckets):
            maybe_shuffled = np.random.permutation(self.buckets[idx]) if self.shuffle else self.buckets[idx]
            batches += np.array_split(maybe_shuffled, self.batches_per_bucket[idx])
        if self.shuffle:
            shuffle(batches)

        for batch in batches:
            yield batch.tolist()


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

train_fi_sampler = BucketSampler(fi['train'], BUCKET_SIZE, BATCH_SIZE, shuffle=True)
train_fr_sampler = BucketSampler(fr['train'], BUCKET_SIZE, BATCH_SIZE, shuffle=True)
train_it_sampler = BucketSampler(it['train'], BUCKET_SIZE, BATCH_SIZE, shuffle=True)

test_fi_sampler = BucketSampler(fi['test'], BUCKET_SIZE, BATCH_SIZE, shuffle=False)
test_fr_sampler = BucketSampler(fr['test'], BUCKET_SIZE, BATCH_SIZE, shuffle=False)
test_it_sampler = BucketSampler(it['test'], BUCKET_SIZE, BATCH_SIZE, shuffle=False)

train_fi = torch.utils.data.DataLoader(fi['train'], batch_sampler=train_fi_sampler, collate_fn=collate_fn)
train_fr = torch.utils.data.DataLoader(fr['train'], batch_sampler=train_fr_sampler, collate_fn=collate_fn)
train_it = torch.utils.data.DataLoader(it['train'], batch_sampler=train_it_sampler, collate_fn=collate_fn)

test_fi = torch.utils.data.DataLoader(fi['test'], batch_sampler=test_fi_sampler, shuffle=False, collate_fn=collate_fn)
test_fr = torch.utils.data.DataLoader(fr['test'], batch_sampler=test_fr_sampler, shuffle=False, collate_fn=collate_fn)
test_it = torch.utils.data.DataLoader(it['test'], batch_sampler=test_it_sampler, shuffle=False, collate_fn=collate_fn)

if __name__ == "__main__":
    dataiter = iter(train_fr)
    print(next(dataiter))
