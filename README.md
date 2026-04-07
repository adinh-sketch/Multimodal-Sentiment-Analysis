
# Multimodal-Sentiment-Analysis

This project performs sentiment analysis on social media posts using multimodal learning by combining both images and text.
The dataset used is MVSA-Multiple, which provides tweets paired with images and annotated sentiment labels. Data link: https://mcrlab.net/research/mvsa-sentiment-analysis-on-multi-view-social-data/

Demo: https://sentiment-fusion-hub.replit.app

3 models were used:

Text-Only Model (BERT)

Image-Only Model (EfficientNetB3)

Multimodal Fusion Model (BERT + EfficientNetB3)


## Model 1 — BERT (Text Only)
BERT stands for Bidirectional Encoder Representations from Transformers. It was originally trained by Google on a massive
amount of text from the internet, so it already understands language very well before we even touch it.
What we do is take that pretrained BERT and fine-tune it specifically for sentiment. The tweet text gets tokenised — broken into
small word pieces — and fed into 12 transformer layers that process all tokens simultaneously and learn how words relate to each
other in both directions. The special CLS token at position zero accumulates a summary of the entire sentence. We then pass that
summary through a classification head that outputs three scores — one for each sentiment class. To make it more accurate we
use multi-sample dropout, which applies five different random dropout masks and averages the results, acting like a small
ensemble inside a single model.
Result from notebook: Test Accuracy = 58.33% | Macro F1 = 0.5789 | Negative class F1 = 0.5915 (+0.2571 vs original BERT)
## Model 2 — EfficientNetB3 (Image Only)
EfficientNetB3 is a state-of-the-art image classification model that was pretrained on ImageNet — 1.2 million labelled images. It
uses a technique called compound scaling which simultaneously scales the depth, width, and resolution of the network together
rather than just making it deeper like older models.
We remove the original 1000-class ImageNet head and attach our own 3-class sentiment head. Training happens in two phases.
In phase 1 the entire backbone is frozen and only our new head trains at a high learning rate — this warms up the head without
risking destroying the pretrained features. In phase 2 the top two blocks of the backbone are unfrozen and fine-tuned at a very low
learning rate so the model adapts its high-level visual features to understand sentiment without forgetting what it learned from
ImageNet.
Result from notebook: Test Accuracy = 47.50% | Macro F1 = 0.4623 | 5 epochs (2 frozen phase + 3 unfrozen phase) 
## Model 3 — Multimodal Gated Fusion (Text + Image)
This is the most powerful model and the original contribution of this project. It runs BERT and EfficientNetB3 in parallel — one
processes the tweet text, the other processes the image — and then combines their outputs using a mechanism called gated
fusion.
The key innovation is the gate. Instead of simply concatenating the two feature vectors and hoping the classifier figures it out, the
gate learns a weight alpha for each sample that controls how much to trust the text versus the image. For a sarcastic tweet where
the image contradicts the caption, the gate can learn to downweight one modality. For a tweet with no text, the gate pushes alpha
to zero and relies entirely on the image. The final classifier receives all three signals — the text projection, the image projection,
and the gated combination — giving it the richest possible input to make a decision.
Result from notebook: Test Accuracy = 61.67% | Macro F1 = 0.6161 | BEST MODEL | 3 epochs | 122.28M params | Outperforms both individual models
