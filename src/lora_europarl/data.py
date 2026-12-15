import os
import re
import math
import torch
import tiktoken
import numpy as np

import random
from operator import itemgetter
from datasets import concatenate_datasets, load_dataset, load_from_disk, DatasetDict

from torch.utils.data import Sampler


LANGS = "BG|CS|DA|DE|EL|EN|ES|ET|FI|FR|GA|HU|IT|LT|LV|MT|NL|PL|PT|RO|SK|SL|SV"
TAG = re.compile(rf"\s*\((?:{LANGS})\)\s*")

enc = tiktoken.get_encoding("r50k_base")
assert enc.decode(enc.encode("hello world")) == "hello world"

path = os.path.join('.', 'data', 'europarl', 'processed')

SEED = 7
rng = random.Random(SEED)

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

    seen = set()
    def is_unseen(data):
        key = (tuple(data['src']), tuple(data['tgt']))

        if key in seen:
            return False

        seen.add(key)
        return True

    return ds.filter(lambda k: ((len(k['src']) > 0 and len(k['src']) <= LENGTH_CAP) and
                                (len(k['tgt']) > 2 and len(k['tgt']) <= LENGTH_CAP + 2) and
                                is_unseen(k)))

# def intersect_and_split(datasets, split=0.1):
#     # Intersect the datasets in the target language and select a test set as big as required by the largest set.
#     assert split > 0.0 and split < 1.0
#
#     keys = [[ tuple(x) for x in ds['tgt'] ] for ds in datasets ]
#     common = set(keys[0]).intersection(*keys[1:])
#
#     n_test = max(int(ds.num_rows * split) for ds in datasets)
#     assert n_test < len(common)
#
#     # sorted() is needed to counteract the set randomization.
#     test_keys = rng.sample(sorted(common), n_test)
#
#     return [ DatasetDict(
#         train=ds.select([ i for i, t in enumerate(k) if t not in test_keys ]),
#         test=ds.select([ i for i, t in enumerate(k) if t in test_keys ])
#     ) for ds, k in zip(datasets, keys) ]

def intersect_and_split(datasets, split=0.1):
    # Claude implementation of intersect_and_split
    import pyarrow as pa
    import pyarrow.compute as pc

    def tgt_keys(ds, col='tgt'):
        arr = ds.with_format('arrow')[col]
        arr = arr.combine_chunks() if isinstance(arr, pa.ChunkedArray) else arr
        offsets = arr.offsets.to_numpy().astype(np.int64)
        values = arr.values.to_numpy()
        return pa.LargeBinaryArray.from_buffers(
            pa.large_binary(), len(arr),
            [None, pa.py_buffer(offsets * values.itemsize), pa.py_buffer(values.view(np.uint8))])

    keys = [tgt_keys(ds) for ds in datasets]
    common = pc.unique(keys[0])
    for k in keys[1:]:
        common = common.filter(pc.is_in(common, value_set=k))
    n_test = max(int(ds.num_rows * split) for ds in datasets)
    assert n_test < len(common)
    common = common.take(pc.sort_indices(common))   # deterministic order
    pick = np.random.default_rng(SEED).choice(len(common), n_test, replace=False)
    test_keys = common.take(pa.array(pick))
    out = []
    for ds, k in zip(datasets, keys):
        m = pc.is_in(k, value_set=test_keys).to_numpy(zero_copy_only=False)
        out.append(DatasetDict(train=ds.select(np.flatnonzero(~m)),
                               test=ds.select(np.flatnonzero(m))))
    return out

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
            rng.shuffle(batches)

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

    fi = preprocess_dataset(de_fi, 'fi', 'de')
    fr = preprocess_dataset(de_fr, 'fr', 'de')
    it = preprocess_dataset(de_it, 'it', 'de')

    fi, fr, it = intersect_and_split([fi, fr, it], split=0.1)

    fi.save_to_disk(os.path.join(path, 'finnish'))
    fr.save_to_disk(os.path.join(path, 'french'))
    it.save_to_disk(os.path.join(path, 'italian'))


print(fr)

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
