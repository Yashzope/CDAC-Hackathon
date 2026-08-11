import json
import collections

class Vocab:
    def __init__(self):
        self.token_to_idx = {"<pad>": 0, "<unk>": 1}
        self.idx_to_token = ["<pad>", "<unk>"]
        
        self.intent_to_idx = {}
        self.idx_to_intent = []
        
        self.tag_to_idx = {}
        self.idx_to_tag = []

    def build_vocab(self, train_jsonl_path, min_freq=1):
        token_counts = collections.Counter()
        intents = set()
        tags = set()
        
        with open(train_jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                token_counts.update(item["tokens"])
                intents.add(item["intent"])
                tags.update(item["bio_tags"])
                
        # Add tokens meeting min_freq
        for token, count in token_counts.items():
            if count >= min_freq and token not in self.token_to_idx:
                self.token_to_idx[token] = len(self.idx_to_token)
                self.idx_to_token.append(token)
                
        # Sort and add intents
        sorted_intents = sorted(list(intents))
        for intent in sorted_intents:
            if intent not in self.intent_to_idx:
                self.intent_to_idx[intent] = len(self.idx_to_intent)
                self.idx_to_intent.append(intent)
                
        # Sort and add tags
        sorted_tags = sorted(list(tags))
        for tag in sorted_tags:
            if tag not in self.tag_to_idx:
                self.tag_to_idx[tag] = len(self.idx_to_tag)
                self.idx_to_tag.append(tag)

    def save(self, filepath):
        data = {
            "token_to_idx": self.token_to_idx,
            "idx_to_token": self.idx_to_token,
            "intent_to_idx": self.intent_to_idx,
            "idx_to_intent": self.idx_to_intent,
            "tag_to_idx": self.tag_to_idx,
            "idx_to_tag": self.idx_to_tag
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        vocab = cls()
        vocab.token_to_idx = data["token_to_idx"]
        vocab.idx_to_token = data["idx_to_token"]
        vocab.intent_to_idx = data["intent_to_idx"]
        vocab.idx_to_intent = data["idx_to_intent"]
        vocab.tag_to_idx = data["tag_to_idx"]
        vocab.idx_to_tag = data["idx_to_tag"]
        return vocab

    def encode_tokens(self, tokens):
        return [self.token_to_idx.get(t, self.token_to_idx["<unk>"]) for t in tokens]

    def encode_tags(self, tags):
        return [self.tag_to_idx.get(t, self.tag_to_idx.get("O", 0)) for t in tags]

    def encode_intent(self, intent):
        return self.intent_to_idx[intent]
