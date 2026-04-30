from langgraph.checkpoint.memory import MemorySaver

from news_genie.graph.builder import compile_app


def test_compile_app_with_memory_saver():
    graph = compile_app(MemorySaver())
    assert graph is not None
