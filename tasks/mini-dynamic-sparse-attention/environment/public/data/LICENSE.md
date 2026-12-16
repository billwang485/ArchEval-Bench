# Trace data attribution and terms

These Q/K/V arrays were generated from the pinned BERT model and WikiText-2 test articles
identified in the accompanying manifest.json or public source.json. They are modified numerical material: CPU float32 projections,
selection by the recorded article/layer/head/query protocol, then signed Q4.4 conversion.
Raw article text, model weights, and third-party model implementation code are not included.

The trace fixtures in this directory are provided under Creative Commons Attribution-ShareAlike
3.0 Unported: https://creativecommons.org/licenses/by-sa/3.0/ . This applies to these data
fixtures, not to the task's independently written software or RTL. The upstream dataset card
also lists the GNU Free Documentation License as an alternative.

Attribution: Stephen Merity, Caiming Xiong, James Bradbury and Richard Socher, *Pointer Sentinel
Mixture Models* (2016), WikiText, Salesforce Research; the Wikipedia contributors and article
links listed in the accompanying provenance JSON. Source: https://huggingface.co/datasets/Salesforce/wikitext at
b08601e04326c79dfdd32d625aee71d232d685c3, wikitext-2-raw-v1, test split.
No endorsement is implied. Article-title/source links and revisions are retained for attribution.

The model distribution is google-bert/bert-base-uncased at
86b5e0934494bd15c9632b12f734a8a67f723594, whose model card declares Apache-2.0:
https://huggingface.co/google-bert/bert-base-uncased . BERT: Jacob Devlin, Ming-Wei Chang,
Kenton Lee and Kristina Toutanova, *BERT: Pre-training of Deep Bidirectional Transformers for
Language Understanding* (2018/2019). Model weights are downloaded by the author-only extractor
and not redistributed in this task.
