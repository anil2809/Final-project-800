# Caption Studio

**Anil Telaprolu and Likith Kanumuri** · AAI 800 · Stevens Institute of Technology

We built Caption Studio to answer a question about image captioning. If a model can already see the image, how much does it help to give it descriptions of similar scenes?

You can try both versions on the same photo. Here’s what they wrote for one of the samples in the demo.

<img src="demo/assets/bus.jpg" alt="Buses parked along a street beside a stone building" width="440">

| Model | Generated caption |
| --- | --- |
| Visual only | a large double decker bus parked on a city street. |
| Visual + retrieved captions | a passenger bus is parked next to a building. |

Both models pick up on the bus. The first calls it a double-decker, a detail the photo doesn’t support. The second describes where it’s parked. We chose this example because the difference is easy to see. On other images, retrieval can introduce mistakes of its own.

## Run the demo on Windows

You’ll need Python 3.12, Git and Git LFS. The model files and retrieval bank take about 557 MB. In PowerShell, run

```powershell
git lfs install
git clone https://github.com/anil2809/Final-project-800.git
cd Final-project-800
git lfs pull
& ".\Open Caption Studio.cmd"
```

The launcher creates a Python environment and installs the dependencies on the first run. Keep the terminal open while you use the app. If the browser doesn’t open automatically, visit [http://127.0.0.1:7860](http://127.0.0.1:7860). Press **Ctrl+C** in the terminal to stop the server.

Once setup is complete, captioning runs locally. Your photos stay on your computer. The first caption takes a little longer because the app loads the models into memory.

If the launcher reports missing model files, run `git lfs pull` inside the cloned folder. If you downloaded a ZIP, use the clone commands above to get the large files.

## What to try

1. Pick the bus or flower photo, or upload a JPG, PNG or WebP file up to 12 MB and 24 megapixels.
2. Leave **Also generate a visual-only caption** checked and click **Generate caption**. Compare the objects, counts and actions in both sentences with the photo.
3. Open **Explore the semantic context** to read the five training captions the model retrieved. Look for details that appear in those captions but are missing from the photo.
4. Click **Replay** to see which words the model filled in first. The slider lets you inspect each step of the same generation.

## How it works

We use a frozen CLIP ViT-B/32 image encoder in two ways. It gives the model 50 visual tokens and produces a vector that we use to search a bank of 50,029 COCO training captions. The joint model combines the visual tokens with five retrieved caption embeddings. The visual-only model uses the same image features without the five extra embeddings.

Our four-layer BERT model predicts the caption length and starts with the words masked. At each step, it fills in the positions it’s most confident about. This takes at most 12 steps. Once the model commits to a word, that word stays in place, so an early mistake can carry through to the final sentence.

The rotating dots show a three-dimensional projection of 180 training captions, the uploaded image and its five matches. We find the matches in the original 512-dimensional space. Projecting them into three dimensions can change how close they look on screen.

## What we measured

We trained both versions for six epochs on the same 10,000 COCO images. We repeated the comparison with three training seeds and scored each run on the same 1,000 validation images.

| Model | Mean validation CIDEr |
| --- | ---: |
| Visual only | 0.8575 |
| Visual + retrieved captions | 0.8929 |

The joint model scored higher in all three runs, with a **4.12% relative gain** in mean CIDEr. CIDEr measures agreement with human-written captions. A higher score can still come with repeated phrases, wrong counts or incorrect relationships.

The app loads the seed 42 checkpoints, so the score shown on the main screen is for that run. We used validation scores to choose checkpoints. The separate 1,000-image test set remains unscored.

This repository contains the live demo and trained checkpoints. The [decoder](demo/masked.py), [image encoder and retrieval code](demo/inference.py), [visualization and replay code](demo/telemetry.py) and [saved study details](demo/assets/study.json) are included. The training scripts and full dataset are outside this repository.

The two sample photos come from COCO 2014 validation images 25433 and 1340. The project uses [MS COCO](https://cocodataset.org/), [OpenAI CLIP](https://huggingface.co/openai/clip-vit-base-patch32) and [Google’s compact BERT checkpoint](https://huggingface.co/google/bert_uncased_L-4_H-256_A-4).
