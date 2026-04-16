"""
tests/test_memory.py
Unit tests for the memory module (short-term + vector store).
"""

import unittest


class TestShortTermMemory(unittest.TestCase):
    """Test the short-term memory buffer."""

    def test_add_and_retrieve(self):
        from memory.short_term import ShortTermMemory
        mem = ShortTermMemory()
        mem.add("First observation", entry_type="observation")
        mem.add("A plan step", entry_type="plan")
        self.assertEqual(len(mem), 2)

    def test_get_by_type(self):
        from memory.short_term import ShortTermMemory
        mem = ShortTermMemory()
        mem.add("obs 1", entry_type="observation")
        mem.add("plan 1", entry_type="plan")
        mem.add("obs 2", entry_type="observation")

        observations = mem.get_by_type("observation")
        self.assertEqual(len(observations), 2)
        plans = mem.get_by_type("plan")
        self.assertEqual(len(plans), 1)

    def test_get_recent(self):
        from memory.short_term import ShortTermMemory
        mem = ShortTermMemory()
        for i in range(10):
            mem.add(f"entry {i}", entry_type="observation")

        recent = mem.get_recent(3)
        self.assertEqual(len(recent), 3)
        self.assertEqual(recent[0].content, "entry 7")
        self.assertEqual(recent[2].content, "entry 9")

    def test_to_text(self):
        from memory.short_term import ShortTermMemory
        mem = ShortTermMemory()
        mem.add("hello", entry_type="thought")
        text = mem.to_text()
        self.assertIn("[THOUGHT]", text)
        self.assertIn("hello", text)

    def test_max_entries_eviction(self):
        from memory.short_term import ShortTermMemory
        mem = ShortTermMemory(max_entries=5)
        for i in range(10):
            mem.add(f"entry {i}", entry_type="observation")
        self.assertEqual(len(mem), 5)
        # Should keep the last 5
        self.assertEqual(mem.get_all()[0].content, "entry 5")

    def test_clear(self):
        from memory.short_term import ShortTermMemory
        mem = ShortTermMemory()
        mem.add("data", entry_type="observation")
        mem.clear()
        self.assertEqual(len(mem), 0)


class TestVectorStoreMemory(unittest.TestCase):
    """Test the vector store memory (requires Ollama running with nomic-embed-text)."""

    def test_add_and_search(self):
        from memory.vector_store import VectorStoreMemory
        store = VectorStoreMemory()

        # Add some texts
        count = store.add_texts([
            "Few-shot learning is a machine learning approach that trains models with very few examples.",
            "Medical imaging uses techniques like MRI and CT scans to create visual representations of the body.",
            "Transformers are a type of neural network architecture used in natural language processing.",
        ])
        self.assertGreater(count, 0)

        # Search
        results = store.search("machine learning with limited data", top_k=2)
        self.assertGreater(len(results), 0)
        # The first result should be about few-shot learning
        self.assertIn("few", results[0].page_content.lower())

    def test_clear_resets_store(self):
        from memory.vector_store import VectorStoreMemory
        store = VectorStoreMemory()
        store.add_texts(["test document"])
        store.clear()
        self.assertFalse(store.is_initialized)


if __name__ == "__main__":
    unittest.main()
