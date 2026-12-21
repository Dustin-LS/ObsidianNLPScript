import os
import random
import sys
import tempfile

import nltk
from nltk.corpus import wordnet as wn
import gensim
from gensim import corpora
from spacy.lang.en import English

#~~~~~~ BEGINNING OF VARIABLES SECTION ~~~~~~~#
# Any file in this path (including subdirectories) will be analyzed.
# You can also pass the path on the command line: py MDTagger.py "D:/My Vault"
path = "D:/Notes/AssocMemex/markdownNotes"

# The lower the number, the more data will be collected and analyzed.
# Each line of a note is skipped with this probability before training.
# Recommended is around .2, but depends on how large of files you're analyzing.
# The longer the documents, the higher this number can be. (between zero and one)
PercentTrainingData = .2

# The higher the number, the more potential associations may be found.
# Recommended is ~5 topics, run script again to find more.
NUM_TOPICS = 5

# Only files ending in this extension are analyzed. Use ".txt" for plain text notes.
FILE_EXTENSION = ".md"

# Encoding used to read and write notes. Obsidian saves notes as UTF-8.
ENCODING = "utf-8"
#~~~~~~~~ END OF VARIABLES SECTION ~~~~~~~~~~~#

TAG_START = "The following Tags have been added automatically"
TAG_END = "End of Automatic Tag Area"

parser = English()


def ensure_nltk_data():
    """Download the NLTK data this script needs, only if it isn't already installed."""
    for resource, location in (("wordnet", "corpora/wordnet"),
                               ("stopwords", "corpora/stopwords")):
        try:
            nltk.data.find(location)
        except LookupError:
            nltk.download(resource, quiet=True)
            try:
                nltk.data.find(location)
            except LookupError:
                print("Could not download the NLTK '" + resource + "' data.")
                print("Check your internet connection, or run this once in Python:")
                print("    import nltk; nltk.download('" + resource + "')")
                sys.exit(1)


def tokenize(text):
    lda_tokens = []
    for token in parser(text):
        if token.orth_.isspace():
            continue
        elif token.like_url:
            lda_tokens.append('URL')
        elif token.orth_.startswith('@'):
            lda_tokens.append('SCREEN_NAME')
        else:
            lda_tokens.append(token.lower_)
    return lda_tokens


def get_lemma(word):
    lemma = wn.morphy(word)
    return word if lemma is None else lemma


def prepare_text_for_lda(text, stop_words):
    tokens = tokenize(text)
    tokens = [token for token in tokens if len(token) > 4]
    tokens = [token for token in tokens if token not in stop_words]
    return [get_lemma(token) for token in tokens]


def split_tag_block(lines):
    """Separate a note's own text from the automatic tag block.

    Returns (body_lines, old_tags). If the note has no complete tag block,
    every line is returned as body and old_tags is empty.
    """
    stripped = [line.rstrip("\r\n") for line in lines]
    try:
        start = stripped.index(TAG_START)
        end = stripped.index(TAG_END, start + 1)
    except ValueError:
        return lines, []

    old_tags = []
    for tag in stripped[start + 1:end]:
        tag = tag.strip()
        if tag and tag not in old_tags:
            old_tags.append(tag)

    # Drop the blank separator line this script writes before the block,
    # so re-running doesn't add a new blank line every time.
    body_end = start
    if body_end > 0 and stripped[body_end - 1] == "":
        body_end -= 1
    body = lines[:body_end] + lines[end + 1:]
    return body, old_tags


def find_topics(body_lines, stop_words):
    """Train a topic model on one note and return the top word of each topic.

    Returns an empty list if the note doesn't have enough usable words.
    """
    text_data = []
    for line in body_lines:
        tokens = prepare_text_for_lda(line, stop_words)
        if tokens and random.random() > PercentTrainingData:
            text_data.append(tokens)

    dictionary = corpora.Dictionary(text_data)
    if len(dictionary) == 0:
        return []
    corpus = [dictionary.doc2bow(text) for text in text_data]

    ldamodel = gensim.models.ldamodel.LdaModel(
        corpus, num_topics=NUM_TOPICS, id2word=dictionary, passes=15)

    topics = []
    for topic_id in range(ldamodel.num_topics):
        word, _weight = ldamodel.show_topic(topic_id, topn=1)[0]
        if word not in topics:
            topics.append(word)
    return topics


def write_atomically(filepath, text):
    """Write to a temp file beside the note, then swap it in, so a crash can't leave a half-written note."""
    folder = os.path.dirname(filepath)
    fd, temp_path = tempfile.mkstemp(dir=folder, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding=ENCODING, newline="") as f:
            f.write(text)
        os.replace(temp_path, filepath)
    except BaseException:
        if os.path.exists(temp_path):
            os.remove(temp_path)
        raise


def tag_file(filepath, stop_words):
    # newline="" keeps each line's original ending (\n or \r\n) untouched.
    with open(filepath, "r", encoding=ENCODING, newline="") as f:
        lines = f.readlines()

    body, old_tags = split_tag_block(lines)
    topics = find_topics(body, stop_words)
    if not topics:
        print("\nUnable to gather enough training data. Perhaps the file is too small:")
        print(filepath)
        return

    new_tags = []
    for word in topics:
        tag = "[[" + word + "]]"
        if tag not in old_tags and tag not in new_tags:
            new_tags.append(tag)

    newline = "\r\n" if lines and lines[0].endswith("\r\n") else "\n"
    if body and not body[-1].endswith(("\n", "\r")):
        body[-1] += newline

    block = [TAG_START] + new_tags + old_tags + [TAG_END]
    text = "".join(body) + newline + "".join(line + newline for line in block)
    write_atomically(filepath, text)


def find_notes(root_path):
    notes = []
    for root, dirs, files in os.walk(root_path):
        # Skip hidden folders such as .obsidian, .trash and .git.
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for file in files:
            if file.lower().endswith(FILE_EXTENSION):
                notes.append(os.path.join(root, file))
    return notes


def main():
    root_path = sys.argv[1] if len(sys.argv) > 1 else path
    if not os.path.isdir(root_path):
        print("Folder not found: " + root_path)
        print("Set the path variable in MDTagger.py, or pass the folder on the command line.")
        sys.exit(1)

    ensure_nltk_data()
    stop_words = set(nltk.corpus.stopwords.words('english'))

    for filepath in find_notes(root_path):
        if os.path.getsize(filepath) == 0:
            continue
        try:
            tag_file(filepath, stop_words)
        except UnicodeDecodeError:
            print("\nWarning: file is not valid " + ENCODING + " text, skipped:")
            print(filepath)
        except Exception as error:
            print("\nError while tagging, file left unchanged:")
            print(filepath)
            print(repr(error))


if __name__ == "__main__":
    main()
