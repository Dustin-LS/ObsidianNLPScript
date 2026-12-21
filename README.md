# ObsidianNLPScript
Memex II - Knowledge Creation Through Association
Personal knowledge bases have been a topic of discussion amongst researchers for decades. Creating a consultable and dynamic tool for knowledge creation has been a goal of many researchers throughout the last century. Through the advent of newer technologies I believe a proper interface for a knowledge base is finally possible. This repo attempts to integrate Natural language processing through NLTK and Gensim python libraries and a third party app "Obsidian" to create a Memex, as coined by Vannevar Bush in 1945.

These instructions will get you a copy of the project up and running on your local machine for testing and research purposes.

Prerequisites:
The latest stable versions of the following:
Obsidian - https://obsidian.md/
Obsidian lives and works within a folder of exclusively markdown files. You can check out their documentation, but as a pre-requisite your files will also need to be in proper markdown format. 
Python - https://www.python.org/downloads/
I think you can get this from the windows store if you're running windows, but I always have a bad time with anything related to the windows store. I recommend installing it manually. 

The following Python Libraries installed:

use the following command to install each of the libraries:

python -m pip install (packageName)

nltk
gensim
spacy

Here is a complete list of all libraries that are used, in case you run into any troubles:
os, sys, random, tempfile (all built into Python), nltk, gensim, spacy

The first time it runs, the script downloads two small NLTK data sets (wordnet and stopwords), so you will need an internet connection for that first run.

in the root directory of the repo, there will be a python script labelled
"MDTagger.py"

Open this file using the rich text editor of your choice. Notepad++ will do fine, but I prefer Visual Studio Code.
Once you are in the file, set the path variable to the path of your obsidian file folder. 
Now, before running the python script, ensure you back up your obsidian file folder. 
The python script will attempt to read and edit every markdown (.md) file in the folder structure. Hidden folders such as .obsidian and .trash are skipped, and empty files are left alone.
Notes are read and written as UTF-8 (Obsidian's default). Files that aren't valid UTF-8 are skipped with a warning, and a note is only rewritten once its new tags are ready, so a failure leaves it unchanged.

Now, navigate to the folder in the command line interface of your choice, and use the command 'py MDTagger.py' to have the script find tags and associations automatically for your files.  
You can also skip editing the file and pass the folder directly: py MDTagger.py "D:/Path/To/Your/Vault"

Each note gets a block at the end listing the topics found as [[links]]. Running the script again keeps the existing tags and adds any new ones.

Congratulations! You now have a functioning prototype of a Memex as I have written about in my paper
"Memex II - Knowledge Creation Through Association"

---

# mdtagger2.py: connections that explain themselves

`mdtagger2.py` is a rewrite of MDTagger. It leaves `MDTagger.py` untouched.

Instead of tagging each note with a few of its own words, it compares every note with every other note. It judges similarity three ways: meaning (EmbeddingGemma), exact terms (BM25 keyword scoring) and the links you already have. Then it tells you why two notes belong together.

It runs on an ordinary laptop CPU, works offline after a one-time model download, and needs no Obsidian community plugins. Everything it writes is plain Markdown that Obsidian's built-in Graph view, Backlinks, Properties and Bases already understand.

## Setup (once, while online)

1. Install Python 3.10 or newer, then the packages:

       python -m pip install -r requirements-mdtagger2.txt

2. EmbeddingGemma requires accepting Google's Gemma licence. Sign in at huggingface.co, open https://huggingface.co/google/embeddinggemma-300m and accept the terms. Then sign in from the command line:

       hf auth login

3. Download the model into `models/` next to the script (about 1.2 GB):

       python mdtagger2.py --download google/embeddinggemma-300m

After this, the script never uses the internet.

## Running it

Back up your vault first.

    python mdtagger2.py "D:/Path/To/Your/Vault"

**Hub mode (default).** For every shared idea the script finds, it writes a hub note in a `Hubs` folder, such as `Hubs/Hub - Route reflector.md`. Each hub:

- links the notes it connects, so in Graph view the hub sits between them;
- explains why they connect: the shared idea, other terms both notes use, how similar they are in meaning (0 to 1), and the passage in each note that matches best.

Your own notes are not edited. Add `--link-back` if you also want each note to list its hubs in a `hubs` property.

Reviewing hubs: open `Hubs/MDTagger Hubs.base` (Bases is a core plugin) or browse the `Hubs` folder. In a hub's properties, set `status` to:

- `accepted` to keep the hub exactly as it is; the script never touches it again;
- `rejected` to drop the connection; those notes are never suggested together again.

Hubs still marked `suggested` are refreshed on every run. If a suggested hub no longer applies, it is deleted, unless you've edited it (or you pass `--keep-stale`), in which case it's left alone.

**Direct mode.** Use this for plain note-to-note links:

    python mdtagger2.py "D:/Path/To/Your/Vault" --direct

Each note gets a `related_suggested` property listing links to its closest notes, plus `related_stretch` for one less obvious match from a different folder. Review them in `MDTagger Review.base`. Move links you want to keep into a `related` property, and links you don't want into `related_rejected`; rejected links are never suggested again. Both modes also write an `MDTagger Report.md` listing every connection and why it was made.

## Time limit

By default the script stops embedding after 30 minutes. Progress is saved in a hidden `.mdtagger` folder inside the vault, and the next run carries on where it stopped. Notes are embedded in rounds (every note's first passage, then every second passage, and so on), so even a run that hits the limit covers the whole vault. After the first full pass, runs only re-embed notes you've changed, which takes seconds to minutes.

    --timebudget 45      # change the limit (minutes)
    --timebudget none    # no limit: embed everything in one run

Removing the limit doesn't change the results. It only means a first run on a large vault finishes in one go instead of over a few runs.

## Other useful options

    --evaluate           hides your existing links and reports how many each method finds again (writes nothing)
    --dry-run            shows what would change without writing anything
    --migrate            removes the old MDTagger.py tag blocks (try with --dry-run first)
    --exclude Templates  ignores a folder (repeatable)
    --top-k 5            connections per note
    --min-similarity 0.5 sets the cut-off yourself (default: calibrated from your existing links)
    --model lsa          no-model fallback (TF-IDF + SVD), useful if PyTorch isn't available

Run `python mdtagger2.py --help` for the full list.

