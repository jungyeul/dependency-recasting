"""Portable word normalization and protected Stanza POS labels."""
import re


def atom(text):
    # Match the ordinary PTB representation accepted by Stanza's reader.
    text = text.replace('(', '-LRB-').replace(')', '-RRB-')
    if text in ('*E*', '*T*', '*O*'):
        text = text.replace('*', '%2A')
    return ''.join('%%%04X' % ord(c) if c.isspace() else c for c in text)


def encode_pos(text):
    # Stanza strips constituency function tags at -=#*. Protect dependency
    # relations/POS without altering the parser or its tree reader.
    return re.sub(r'[-=#*%]', lambda match: '%%%02X' % ord(match[0]), atom(text))


def normalized_word(word):
    word = {'-LRB-': '(', '-RRB-': ')'}.get(word, word)
    if word in ('*E*', '*T*', '*O*'):
        word = word.replace('*', '%2A')
    return ''.join('%%%04X' % ord(c) if c.isspace() else c for c in word)
