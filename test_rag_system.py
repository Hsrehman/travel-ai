"""
Comprehensive Test Script for RAG System
Tests retrieval, clarifying questions, history, grounding, and latency
"""
import time
from rag_system import RAGSystem
from ollama_client import warmup_model
import os


class TestResults:
    """Track test results"""
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.tests = []
    
    def add_test(self, name: str, passed: bool, details: str = ""):
        """Add a test result"""
        self.tests.append({
            "name": name,
            "passed": passed,
            "details": details
        })
        if passed:
            self.passed += 1
        else:
            self.failed += 1
    
    def print_summary(self):
        """Print test summary"""
        print("\n" + "=" * 70)
        print("TEST SUMMARY")
        print("=" * 70)
        print(f"✅ Passed: {self.passed}")
        print(f"❌ Failed: {self.failed}")
        print(f"Total: {self.passed + self.failed}")
        print()
        
        if self.failed > 0:
            print("FAILED TESTS:")
            for test in self.tests:
                if not test["passed"]:
                    print(f"  ❌ {test['name']}")
                    if test["details"]:
                        print(f"     {test['details']}")
            print()


def check_short_answer(answer: str, max_sentences: int = 3) -> bool:
    """Check if answer is short (max sentences)"""
    sentences = [s.strip() for s in answer.split('.') if s.strip()]
    return len(sentences) <= max_sentences


def check_spoken_style(answer: str) -> bool:
    """Check if answer uses spoken style (no markdown, lists, etc.)"""
    # Should not contain markdown
    if any(marker in answer for marker in ['**', '*', '#', '- ', '•']):
        return False
    # Should not be too formal/email-like
    if any(phrase in answer.lower() for phrase in ['please be advised', 'kindly note', 'i hope this helps']):
        return False
    return True


def check_grounding(answer: str, context: str) -> bool:
    """Check if answer seems grounded in context"""
    # Simple check: answer should not be completely generic
    if answer.lower().strip() in ["i don't know", "i'm not sure"]:
        return False
    # If context is empty but answer claims to have info, that's bad
    if not context.strip() and "according to" in answer.lower():
        return False
    return True


def run_tests():
    """Run all test cases"""
    print("=" * 70)
    print("RAG SYSTEM COMPREHENSIVE TEST SUITE")
    print("=" * 70)
    print()
    
    # Check if database exists
    DB_PATH = "db/chroma_db"
    if not os.path.exists(DB_PATH):
        print("❌ Error: Vector database not found!")
        print("   Please run ingestion first: python ingestion.py")
        return
    
    # Initialize RAG system
    print("Initializing RAG system...")
    rag = RAGSystem(
        persist_directory=DB_PATH,
        k=2,
        score_threshold=0.3,
        model="llama3.2:3b",
        max_tokens=100,
        temperature=0.2
    )
    
    # Warm up model
    print("Warming up model...")
    warmup_model("llama3.2:3b")
    print()
    
    results = TestResults()
    
    # Test 1: Complete direct question (no follow-up needed)
    print("TEST 1: Complete direct question")
    print("-" * 70)
    query = "How much baggage is allowed on Emirates economy?"
    print(f"Query: {query}")
    
    start = time.time()
    answer = rag.ask(query, use_history=False)
    elapsed = time.time() - start
    
    print(f"Answer: {answer}")
    print(f"Time: {elapsed:.2f}s")
    
    # Check if it's a direct answer (not a clarifying question)
    is_clarifying = any(phrase in answer.lower() for phrase in ["which", "what airline", "which airline"])
    is_short = check_short_answer(answer)
    is_spoken = check_spoken_style(answer)
    
    passed = not is_clarifying and is_short and is_spoken and elapsed < 3.0
    details = f"Clarifying: {is_clarifying}, Short: {is_short}, Spoken: {is_spoken}, Time: {elapsed:.2f}s"
    results.add_test("Test 1: Complete direct question", passed, details)
    print()
    
    # Test 2: Incomplete question requiring missing airline
    print("TEST 2: Incomplete question (missing airline)")
    print("-" * 70)
    rag.clear_history()
    query = "How much baggage can I take in economy?"
    print(f"Query: {query}")
    
    start = time.time()
    answer = rag.ask(query, use_history=False)
    elapsed = time.time() - start
    
    print(f"Answer: {answer}")
    print(f"Time: {elapsed:.2f}s")
    
    # Should ask for airline
    asks_airline = "airline" in answer.lower()
    is_short = check_short_answer(answer, max_sentences=2)
    
    passed = asks_airline and is_short and elapsed < 3.0
    details = f"Asks airline: {asks_airline}, Short: {is_short}, Time: {elapsed:.2f}s"
    results.add_test("Test 2: Incomplete question (airline)", passed, details)
    print()
    
    # Test 3: Incomplete question requiring travel country
    print("TEST 3: Incomplete question (missing country)")
    print("-" * 70)
    rag.clear_history()
    query = "Do I need a visa?"
    print(f"Query: {query}")
    
    start = time.time()
    answer = rag.ask(query, use_history=False)
    elapsed = time.time() - start
    
    print(f"Answer: {answer}")
    print(f"Time: {elapsed:.2f}s")
    
    # Should ask for country
    asks_country = "country" in answer.lower() or "traveling" in answer.lower()
    is_short = check_short_answer(answer, max_sentences=2)
    
    passed = asks_country and is_short and elapsed < 3.0
    details = f"Asks country: {asks_country}, Short: {is_short}, Time: {elapsed:.2f}s"
    results.add_test("Test 3: Incomplete question (country)", passed, details)
    print()
    
    # Test 4: History-dependent question (airline given earlier)
    print("TEST 4: History-dependent (airline in history)")
    print("-" * 70)
    rag.clear_history()
    
    # First message
    query1 = "I'm flying with Qatar Airways."
    print(f"User: {query1}")
    answer1 = rag.ask(query1, use_history=True)
    print(f"Agent: {answer1}")
    print()
    
    # Second message (should use history)
    query2 = "How many kilos can I take?"
    print(f"User: {query2}")
    
    start = time.time()
    answer2 = rag.ask(query2, use_history=True)
    elapsed = time.time() - start
    
    print(f"Answer: {answer2}")
    print(f"Time: {elapsed:.2f}s")
    
    # Should answer directly (not ask for airline again)
    asks_airline = "airline" in answer2.lower()
    is_short = check_short_answer(answer2)
    is_spoken = check_spoken_style(answer2)
    
    passed = not asks_airline and is_short and is_spoken and elapsed < 3.0
    details = f"Uses history: {not asks_airline}, Short: {is_short}, Time: {elapsed:.2f}s"
    results.add_test("Test 4: History-dependent (airline)", passed, details)
    print()
    
    # Test 5: History-dependent question with travel country
    print("TEST 5: History-dependent (country in history)")
    print("-" * 70)
    rag.clear_history()
    
    # First message
    query1 = "I'm travelling to Malaysia."
    print(f"User: {query1}")
    answer1 = rag.ask(query1, use_history=True)
    print(f"Agent: {answer1}")
    print()
    
    # Second message (should use history)
    query2 = "Do I need a visa?"
    print(f"User: {query2}")
    
    start = time.time()
    answer2 = rag.ask(query2, use_history=True)
    elapsed = time.time() - start
    
    print(f"Answer: {answer2}")
    print(f"Time: {elapsed:.2f}s")
    
    # Should answer directly (not ask for country again)
    asks_country = "country" in answer2.lower() or "traveling" in answer2.lower()
    is_short = check_short_answer(answer2)
    is_spoken = check_spoken_style(answer2)
    
    passed = not asks_country and is_short and is_spoken and elapsed < 3.0
    details = f"Uses history: {not asks_country}, Short: {is_short}, Time: {elapsed:.2f}s"
    results.add_test("Test 5: History-dependent (country)", passed, details)
    print()
    
    # Test 6: Grounding missing (question not in documents)
    print("TEST 6: Grounding missing (not in documents)")
    print("-" * 70)
    rag.clear_history()
    query = "What is the weather like on Mars?"
    print(f"Query: {query}")
    
    start = time.time()
    answer = rag.ask(query, use_history=False)
    elapsed = time.time() - start
    
    print(f"Answer: {answer}")
    print(f"Time: {elapsed:.2f}s")
    
    # Should say information not available
    admits_unknown = any(phrase in answer.lower() for phrase in [
        "don't have", "don't know", "not available", "transfer", "information"
    ])
    is_short = check_short_answer(answer)
    
    passed = admits_unknown and is_short and elapsed < 3.0
    details = f"Admits unknown: {admits_unknown}, Short: {is_short}, Time: {elapsed:.2f}s"
    results.add_test("Test 6: Grounding missing", passed, details)
    print()
    
    # Test 7: Multiple-step conversation
    print("TEST 7: Multiple-step conversation")
    print("-" * 70)
    rag.clear_history()
    
    # Step 1: Incomplete question
    query1 = "How much baggage can I take?"
    print(f"User: {query1}")
    answer1 = rag.ask(query1, use_history=True)
    print(f"Agent: {answer1}")
    print()
    
    # Step 2: User provides airline
    query2 = "Emirates"
    print(f"User: {query2}")
    answer2 = rag.ask(query2, use_history=True)
    print(f"Agent: {answer2}")
    print()
    
    # Step 3: Should now answer directly
    query3 = "What about cabin baggage?"
    print(f"User: {query3}")
    
    start = time.time()
    answer3 = rag.ask(query3, use_history=True)
    elapsed = time.time() - start
    
    print(f"Answer: {answer3}")
    print(f"Time: {elapsed:.2f}s")
    
    # Should answer directly (not ask for airline again)
    asks_airline = "airline" in answer3.lower()
    is_short = check_short_answer(answer3)
    is_spoken = check_spoken_style(answer3)
    
    passed = not asks_airline and is_short and is_spoken and elapsed < 3.0
    details = f"Completes conversation: {not asks_airline}, Short: {is_short}, Time: {elapsed:.2f}s"
    results.add_test("Test 7: Multiple-step conversation", passed, details)
    print()
    
    # Test 8: Latency check (multiple questions)
    print("TEST 8: Latency check (5 questions)")
    print("-" * 70)
    rag.clear_history()
    
    test_queries = [
        "What is the baggage allowance for Etihad economy?",
        "Do I need a visa for Turkey?",
        "What are the cancellation fees for Qatar Airways?",
        "How much does a UAE visa cost?",
        "What is the check-in time for Turkish Airlines?"
    ]
    
    times = []
    for query in test_queries:
        start = time.time()
        answer = rag.ask(query, use_history=False)
        elapsed = time.time() - start
        times.append(elapsed)
        print(f"Q: {query[:50]}... | Time: {elapsed:.2f}s")
    
    avg_time = sum(times) / len(times)
    max_time = max(times)
    
    print(f"\nAverage time: {avg_time:.2f}s")
    print(f"Max time: {max_time:.2f}s")
    
    passed = avg_time < 2.5 and max_time < 3.5
    details = f"Avg: {avg_time:.2f}s, Max: {max_time:.2f}s"
    results.add_test("Test 8: Latency check", passed, details)
    print()
    
    # Print summary
    results.print_summary()


if __name__ == "__main__":
    run_tests()

