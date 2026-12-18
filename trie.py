class TrieNode:
    def __init__(self):
        self.children = {}
        self.is_end_of_word = False
        self.frequency = 0


class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word, frequency):
        current = self.root

        for char in word:
            if char not in current.children:
                current.children[char] = TrieNode()

            current = current.children[char]

        current.is_end_of_word = True
        current.frequency = frequency

    def _find_node(self, prefix):
        current = self.root

        for char in prefix:
            if char not in current.children:
                return None

            current = current.children[char]

        return current

    def search(self, word):
        node = self._find_node(word)
        return node is not None and node.is_end_of_word

    def starts_with(self, prefix):
        node = self._find_node(prefix)
        return node is not None

    def prefix_search(self, prefix):
        node = self._find_node(prefix)

        if node is None:
            return []

        results = []
        stack = [(node, prefix)]

        while stack:
            current_node, current_word = stack.pop()

            if current_node.is_end_of_word:
                results.append(
                    (current_word, current_node.frequency)
                )

            for char, child in current_node.children.items():
                stack.append((child, current_word + char))

        return results
