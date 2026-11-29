import re
import torch

from datasets import load_dataset, concatenate_datasets


LANGS = "BG|CS|DA|DE|EL|EN|ES|ET|FI|FR|GA|HU|IT|LT|LV|MT|NL|PL|PT|RO|SK|SL|SV"
TAG = re.compile(rf"\s*\((?:{LANGS})\)\s*")

def remap_and_clean(ds, src, tgt):
    return ds.map(lambda k: {
        'src': TAG.sub(' ', k['translation'][src]).strip(),
        'tgt': TAG.sub(' ', k['translation'][tgt]).strip()
    }, remove_columns=ds.column_names)


de_es = load_dataset("Helsinki-NLP/europarl", "de-es", split="train")
de_fr = load_dataset("Helsinki-NLP/europarl", "de-fr", split="train")
de_fi = load_dataset("Helsinki-NLP/europarl", "de-fi", split="train")
de_it = load_dataset("Helsinki-NLP/europarl", "de-it", split="train")

es = remap_and_clean(de_es, 'es', 'de')
fr = remap_and_clean(de_fr, 'fr', 'de')
es_fr = concatenate_datasets([es, fr]).train_test_split(0.1)

fi = remap_and_clean(de_fi, 'fi', 'de').train_test_split(0.1)
it = remap_and_clean(de_it, 'it', 'de').train_test_split(0.1)

train_es_fr = torch.utils.data.DataLoader(es_fr['train'], batch_size=64, shuffle=True)
train_fi = torch.utils.data.DataLoader(fi['train'], batch_size=64, shuffle=True)
train_it = torch.utils.data.DataLoader(it['train'], batch_size=64, shuffle=True)

test_es_fr = torch.utils.data.DataLoader(es_fr['test'], batch_size=64, shuffle=False)
test_fi = torch.utils.data.DataLoader(fi['test'], batch_size=64, shuffle=False)
test_it = torch.utils.data.DataLoader(it['test'], batch_size=64, shuffle=False)

if __name__ == "__main__":
    dataiter = iter(train_es_fr)
    print(next(dataiter))
