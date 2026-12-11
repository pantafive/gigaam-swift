# Tokenizers

The SentencePiece models of the tiny fixture models, copied unchanged from the reference CDN that `gigaam` downloads
from (`https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM/<file>`).

ai-sage publishes the same bytes on Hugging Face, in model repositories whose cards declare `license: mit`:
`v3_e2e_ctc_tokenizer.model` is `tokenizer.model` on the `e2e_ctc` branch of
[ai-sage/GigaAM-v3](https://huggingface.co/ai-sage/GigaAM-v3/tree/e2e_ctc), and the two v4 files are
`e2e_tokenizer.model` and `raw_tokenizer.model` of [ai-sage/GigaAM-v4](https://huggingface.co/ai-sage/GigaAM-v4).
The license text is the MIT license of
[salute-developers/GigaAM](https://github.com/salute-developers/GigaAM/blob/323ca6982c2238f9a7dd728e769dce09e1bcb908/LICENSE),
copyright 2026 Giga, which the converter also ships with every model directory.

| File | SHA-256 |
| --- | --- |
| `v3_e2e_ctc_tokenizer.model` | `0b9a1960898fbfdf5424ab852ea17445eb3da960fba23e977ff100eb0054fbc8` |
| `v4_rnnt_e2e_tokenizer.model` | `f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39` |
| `v4_rnnt_raw_tokenizer.model` | `dcbe2598d1b374065091832970593a06065d498a43fbb1787de73e180d0556bc` |

The digests are the converter's pins in `gigaam_tools/convert.py`, and `tests/test_fixtures.py` checks the files
against them.
