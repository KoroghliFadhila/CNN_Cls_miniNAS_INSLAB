from abc import ABC, abstractmethod
import random


class SearchStrategy(ABC):
    @abstractmethod
    def generate_architecture(self, search_space: dict) -> dict:
        pass


class RandomSearch(SearchStrategy):
    """Randomly picks one architecture from the search space dict."""

    def generate_architecture(self, search_space: dict) -> dict:
        key = random.choice(list(search_space.keys()))
        return search_space[key]
