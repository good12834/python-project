import streamlit as st
import pandas as pd
import numpy as np
from google import genai
from google.genai import types
import os
from dotenv import load_dotenv

# Initialize Google AI client
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None


def generate_with_retry(contents, max_retries=4):
    """Generate a response from the model, retrying on transient 503 errors."""
    import time
    last_error = None
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(model="gemini-2.5-flash", contents=contents)
        except Exception as e:
            last_error = e
            if "503" in str(e) or "UNAVAILABLE" in str(e):
                wait = 2 ** attempt
                st.warning(f"Model is busy (attempt {attempt + 1}/{max_retries}). Retrying in {wait}s...")
                time.sleep(wait)
                continue
            raise
    raise last_error

st.set_page_config(
    page_title="Python Learning App",
    page_icon="🐍",
    layout="wide"
)

# Sidebar navigation
st.sidebar.title("Python Learning Guide")
st.sidebar.markdown("Navigate through Python concepts from beginner to advanced")

modules = [
    "Introduction to Python",
    "Variables and Data Types", 
    "Control Flow",
    "Functions",
    "Lists and Dictionaries",
    "File Operations",
    "Error Handling",
    "Object-Oriented Programming",
    "Modules and Packages",
    "Regular Expressions",
    "Advanced Topics"
]

selected_module = st.sidebar.selectbox("Choose a Module", modules)

# Main content area
st.title("🐍 Python Learning Application")
st.markdown("Learn Python from beginner to advanced levels")

# Initialize session state
if 'step' not in st.session_state:
    st.session_state.step = 1
if 'topic' not in st.session_state:
    st.session_state.topic = selected_module

# Topic sections
topic_content = {
    "Introduction to Python": {
        "content": """Python is a high-level, interpreted programming language known for its readability and simplicity.
        
        **Key Features:**
        - Readable syntax
        - Dynamic typing
        - Extensive standard library
        - Cross-platform support
        - Large community support
        
        **Installation:**
        ```bash
        pip install python
        # Or download from python.org
        ```
        
        **First Program:**
        ```python
        print("Hello, Python!")
        ```
        """,
        "code_example": "print('Hello, World!')",
        "interactive": True
    },
    
    "Variables and Data Types": {
        "content": """Python variables store data. Every variable has a name and a value.
        
        **Variable Declaration:**
        ```python
        variable_name = value
        ```
        
        **Data Types:**
        
        **Numbers:**
        - Integers: `age = 25`
        - Floats: `price = 19.99`
        - Complex: `complex_num = 2+3j`
        
        **Strings:**
        ```python
        name = "Alice"
        message = 'Hello World'
        ```
        
        **Booleans:**
        ```python
        is_student = True
        is_adult = False
        ```
        
        **None:**
        ```python
        value = None
        ```
        """,
        "code_example": """name = "Alice"
age = 25
height = 5.6
is_student = True
print(f"Name: {name}, Age: {age}, Height: {height}")
""",
        "interactive": True
    },
    
    "Control Flow": {
        "content": """Control flow determines the order in which a program executes statements.
        
        **If-Else Statements:**
        ```python
        if condition:
            # Execute if condition is true
        else:
            # Execute if condition is false
        ```
        
        **For Loops:**
        ```python
        for item in sequence:
            # Execute for each item
        ```
        
        **While Loops:**
        ```python
        while condition:
            # Execute while condition is true
        ```
        
        **Example - Guessing Game:**
        ```python
        secret_number = 42
        guess = int(input("Guess a number: "))
        
        if guess == secret_number:
            print("Correct!")
        elif guess < secret_number:
            print("Too low!")
        else:
            print("Too high!")
        ```
        """,
        "code_example": """for i in range(5):
    print(f"Counting: {i}")
print("Loop complete!")
""",
        "interactive": True
    },
    
    "Functions": {
        "content": """Functions are reusable blocks of code that perform specific tasks.
        
        **Function Definition:**
        ```python
def function_name(parameters):
    # Function body
    return value
```
        
        **Parameters:**
        - Required: Must be provided when calling
        - Optional: Have default values
        - Keyword arguments: Name-value pairs
        
        **Return Values:**
        Functions can return one or more values.
        ```python
def greet(name, greeting="Hello"):
    return f"{greeting}, {name}!"
```
        
        **Example - Calculator:**
        ```python
def add(a, b):
    return a + b

def subtract(a, b):
    return a - b

result = add(10, 5)
print(f"Result: {result}")
```
        """,
        "code_example": """def greet(name, greeting="Hello"):
    return f"{greeting}, {name}!"

print(greet("Alice"))
print(greet("Bob", "Hi"))
""",
        "interactive": True
    },
    
    "Lists and Dictionaries": {
        "content": """Lists and dictionaries are essential data structures in Python.
        
        **Lists (Ordered, Mutable):**
        ```python
        fruits = ["apple", "banana", "cherry"]
        numbers = [1, 2, 3, 4, 5]
        ```
        
        **List Operations:**
        - Access: `fruits[0]`
        - Slicing: `fruits[1:3]`
        - Append: `fruits.append("orange")`
        - Remove: `fruits.remove("banana")`
        
        **Dictionaries (Key-Value Pairs):**
        ```python
        person = {
            "name": "Alice",
            "age": 25,
            "city": "New York"
        }
        ```
        
        **Dictionary Operations:**
        - Access: `person["name"]` or `person.get("name")`
        - Add: `person["email"] = "alice@example.com"`
        - Remove: `del person["age"]` or `person.pop("age")`
        
        **Example:**
        ```python
        student = {
            "name": "John",
            "grades": [85, 92, 78],
            "courses": ["Math", "Science", "History"]
        }
        
        for course in student["courses"]:
            print(course)
        ```
        """,
        "code_example": """shopping_list = ["apple", "banana", "cherry"]
shopping_list.append("orange")
print(f"Shopping: {shopping_list}")

student_grades = {"Alice": 85, "Bob": 92, "Charlie": 78}
print(f"Alice's grade: {student_grades.get('Alice')}")
""",
        "interactive": True
    },
    
    "File Operations": {
        "content": """Reading and writing files is essential for persistent data storage.
        
        **Reading Files:**
        ```python
        # Read as text
        with open("file.txt", "r") as file:
            content = file.read()
        
        # Read line by line
        with open("file.txt", "r") as file:
            for line in file:
                print(line.strip())
        ```
        
        **Writing Files:**
        ```python
        with open("output.txt", "w") as file:
            file.write("Hello World")
        
        # Append to file
        with open("log.txt", "a") as file:
            file.write("New log entry\n")
        ```
        
        **File Handling Modes:**
        - "r": Read (default)
        - "w": Write (overwrite)
        - "a": Append
        - "r+": Read and write
        
        **Example - File Processor:**
        ```python
def count_words(filename):
    with open(filename, "r") as file:
        text = file.read()
        words = text.split()
        return len(words)
    
word_count = count_words("document.txt")
print(f"Word count: {word_count}")
```
        """,
        "code_example": """with open("sample.txt", "w") as f:
    f.write("Hello, File World!\n")
    f.write("This is a test file.\n")

with open("sample.txt", "r") as f:
    content = f.read()
    print("File content:")
    print(content)
""",
        "interactive": True
    },
    
    "Error Handling": {
        "content": """Error handling helps programs gracefully handle unexpected situations.
        
        **Try-Except Blocks:**
        ```python
try:
    # Code that might raise an exception
    result = 10 / 0
except ZeroDivisionError:
    # Handle the specific error
    print("Cannot divide by zero!")
except Exception as e:
    # Handle any other exceptions
    print(f"An error occurred: {e}")
```
        
        **finally Block:**
        ```python
try:
    # Risky code
    file = open("data.txt", "r")
    data = file.read()
except:
    print("Error reading file")
finally:
    # Always executed
    if 'file' in locals():
        file.close()
```
        
        **Common Exceptions:**
        - `ValueError`: Invalid value type
        - `TypeError`: Wrong operation type
        - `KeyError`: Missing dictionary key
        - `FileNotFoundError`: File doesn't exist
        - `IndexError`: List index out of range
        
        **Example - Safe Division:**
        ```python
def safe_divide(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        return "Cannot divide by zero"
    except TypeError:
        return "Both inputs must be numbers"
    
print(safe_divide(10, 2))
print(safe_divide(10, 0))
```
        """,
        "code_example": """filename = "nonexistent.txt"
try:
    with open(filename, "r") as f:
        content = f.read()
        print(content)
except FileNotFoundError:
    print(f"Error: File '{filename}' not found")
except Exception as e:
    print(f"Unexpected error: {e}")
""",
        "interactive": True
    },
    
    "Object-Oriented Programming": {
        "content": """Object-Oriented Programming (OOP) organizes code around objects and classes.
        
        **Classes and Objects:**
        ```python
        class Person:
            def __init__(self, name, age):
                self.name = name
                self.age = age
            
            def greet(self):
                return f"Hello, I'm {self.name}"
        
        # Create object
        person1 = Person("Alice", 25)
        person2 = Person("Bob", 30)
        ```
        
        **Key OOP Concepts:**
        
        **Encapsulation:** Bundling data and methods together
        **Inheritance:** Creating new classes from existing ones
        **Polymorphism:** One interface, multiple implementations
        **Abstraction:** Hiding complex implementation details
        
        **Inheritance Example:**
        ```python
        class Animal:
            def speak(self):
                pass
        
        class Dog(Animal):
            def speak(self):
                return "Woof!"
        
        class Cat(Animal):
            def speak(self):
                return "Meow!"
        ```
        
        **Example - Bank Account System:**
        ```python
        class BankAccount:
            def __init__(self, owner, balance=0):
                self.owner = owner
                self.balance = balance
            
            def deposit(self, amount):
                self.balance += amount
                return f"Deposited {amount}"
            
            def withdraw(self, amount):
                if amount <= self.balance:
                    self.balance -= amount
                    return f"Withdrew {amount}"
                else:
                    return "Insufficient funds"
        
        account = BankAccount("Alice", 100)
        print(account.deposit(50))
        print(account.withdraw(200))
        ```
        """,
        "code_example": """class Rectangle:
    def __init__(self, width, height):
        self.width = width
        self.height = height
    
    def area(self):
        return self.width * self.height
    
    def perimeter(self):
        return 2 * (self.width + self.height)

rect = Rectangle(5, 3)
print(f"Area: {rect.area()}")
print(f"Perimeter: {rect.perimeter()}")
""",
        "interactive": True
    },
    
    "Modules and Packages": {
        "content": """Modules and packages organize and reuse code across projects.
        
        **Python Modules:**
        ```python
        # Built-in modules
        import math
        import datetime
        import json
        
        # Use module functions
        print(math.sqrt(16))
        print(datetime.date.today())
        ```
        
        **Creating Modules:**
        ```python
        # my_module.py
        def greet(name):
            return f"Hello, {name}!"
        
        def add(a, b):
            return a + b
        ```
        
        **Using Custom Modules:**
        ```python
        import my_module
        print(my_module.greet("Alice"))
        ```
        
        **Python Packages:**
        ```python
        # Package structure
        mypackage/
        __init__.py
        module1.py
        module2.py
        
        # Install external packages
        pip install package_name
        ```
        
        **Package Imports:**
        ```python
        import pandas as pd
        from collections import Counter
        from sklearn.model_selection import train_test_split
        ```
        
        **Example - Math Utilities Package:**
        ```python
        # math_utils/__init__.py
        from .calculator import Calculator
        from .geometry import Circle, Rectangle
        
        # Use in your code
        from math_utils import Calculator
        calc = Calculator()
        result = calc.multiply(5, 3)
        ```
        """,
        "code_example": """import math
from datetime import date
import json

# Built-in modules usage
print(f"Square root of 16: {math.sqrt(16)}")
print(f"Today's date: {date.today()}")

# JSON operations
data = {"name": "Alice", "age": 25}
json_str = json.dumps(data)
print(f"JSON: {json_str}")
""",
        "interactive": True
    },
    
    "Regular Expressions": {
        "content": """Regular expressions (regex) match and manipulate text patterns.
        
        **Regex Patterns:**
        ```python
        import re
        
        # Basic pattern matching
        text = "Hello 123 World"
        pattern = r"\\d+"  # One or more digits
        match = re.search(pattern, text)
        ```
        
        **Common Regex Metacharacters:**
        - `.` - Any character
        - `^` - Start of line
        - `$" - End of line
        - `*" - Zero or more times
        - `+" - One or more times
        - `?" - Zero or one time
        - `[]" - Character set
        - `\d" - Digit
        - `\w" - Word character
        - `\s" - Whitespace
        
        **String Methods:**
        ```python
        text = "Hello World"
        print(text.upper())  # HELLO WORLD
        print(text.replace("World", "Python"))  # Hello Python
        print(text.split())  # ['Hello', 'World']
        ```
        
        **Example - Email Validation:**
        ```python
        import re
        
        email_pattern = r'^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\\\.[a-zA-Z]{2,}$'
        
        def is_valid_email(email):
            return bool(re.match(email_pattern, email))
        
        print(is_valid_email("alice@example.com"))  # True
        print(is_valid_email("invalid-email"))      # False
        ```
        
        **Example - Password Validator:**
        ```python
        password_pattern = r'^(?=.*[a-z])(?=.*[A-Z])(?=.*\\\\d)(?=.*[@$!%*?&])[A-Za-z\\\\d@$!%*?&]{8,}$'
        
        def is_strong_password(password):
            return bool(re.match(password_pattern, password))
        
        print(is_strong_password("StrongP@ss123"))  # True
        print(is_strong_password("weak"))           # False
        ```
        """,
        "code_example": """import re

# Find all numbers in text
text = "I have 2 apples and 3 bananas"
numbers = re.findall(r"\\\\d+", text)
print(f"Numbers found: {numbers}")

# Replace all vowels with '*'
text = "Hello World"
vowel_replaced = re.sub(r"[aeiouAEIOU]", "*", text)
print(f"Vowel replaced: {vowel_replaced}")
""",
        "interactive": True
    },
    
    "Advanced Topics": {
        "content": """Advanced Python concepts and techniques for professional development.
        
        **Generators:**
        ```python
def count_down(n):
    for i in range(n, 0, -1):
        yield i

# Use generator
generator = count_down(5)
print(list(generator))  # [5, 4, 3, 2, 1]
```
        
        **Decorators:**
        ```python
def decorator_function(func):
    def wrapper(*args, **kwargs):
        print("Before function execution")
        result = func(*args, **kwargs)
        print("After function execution")
        return result
    return wrapper

@decorator_function
def greet(name):
    return f"Hello, {name}!"

print(greet("Alice"))
```
        
        **Context Managers:**
        ```python
class FileManager:
    def __enter__(self):
        self.file = open('data.txt', 'r')
        return self.file
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.file.close()

with FileManager() as file:
    print(file.read())
```
        
        **Lambda Functions:**
        ```python
        # Simple lambda
greet = lambda name: f"Hello, {name}!"
print(greet("Bob"))

# Complex lambda with filter
squares = list(map(lambda x: x**2, range(5)))
print(squares)  # [0, 1, 4, 9, 16]
```
        
        **Example - Advanced Function:**
        ```python
def process_text(text, operations):
    '''Apply multiple text processing operations'''
    result = text
    
    # Remove punctuation
    if 'remove_punctuation' in operations:
        result = re.sub(r'[^\w\s]', '', result)
    
    # Convert to uppercase
    if 'uppercase' in operations:
        result = result.upper()
    
    # Remove stop words
    if 'remove_stopwords' in operations:
        stop_words = ['the', 'and', 'is', 'in', 'it']
        result = ' '.join([word for word in result.split() if word.lower() not in stop_words])
    
    return result

processed = process_text("The quick brown fox jumps over the lazy dog", 
                        ['remove_punctuation', 'uppercase'])
print(processed)  # QUICK BROWN FOX JUMPS OVER LAZY DOG
```
        """,
        "code_example": """# Generator example
def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        yield a
        a, b = b, a + b

fib_sequence = list(fibonacci(10))
print(f"Fibonacci sequence: {fib_sequence}")

# Lambda with filter
numbers = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
even_squares = list(filter(lambda x: x % 2 == 0, map(lambda x: x**2, numbers)))
print(f"Even squares: {even_squares}")
""",
        "interactive": True
    }
}

# Display topic content
selected_topic = topic_content.get(selected_module, topic_content["Introduction to Python"])

col1, col2 = st.columns([2, 1])

with col1:
    st.markdown(f"## {selected_module}")
    st.markdown(selected_topic["content"])
    
with col2:
    st.markdown("### Try This Example")
    st.code(selected_topic["code_example"], language="python")
    
    if selected_topic["interactive"]:
        st.markdown("### Interactive Demo")
        if st.button("Run Example"):
            st.success("Code executed!")
            
# AI Learning Assistant with conversation memory
st.markdown("---")
st.markdown("## 🤖 AI Learning Assistant")
st.caption("This assistant remembers your conversation during this session.")

# Conversation history (memory) stored as a list of {role, content} dicts
if "messages" not in st.session_state:
    st.session_state.messages = []

if st.button("🗑️ Clear Conversation Memory"):
    st.session_state.messages = []
    st.rerun()

# Render stored conversation history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle new user input
if prompt := st.chat_input("Ask me anything about Python:"):
    if not client:
        st.error("AI assistant is unavailable: no API key configured. Add GEMINI_API_KEY to your .env file.")
    else:
        # Record the user's message and display it
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    # Build the full conversation so the model retains memory.
                    # The latest user turn includes a learner-friendly framing.
                    contents = []
                    for m in st.session_state.messages[:-1]:
                        contents.append(types.Content(
                            role=m["role"],
                            parts=[types.Part.from_text(text=m["content"])]
                        ))
                    last_user = st.session_state.messages[-1]["content"]
                    contents.append(types.Content(
                        role="user",
                        parts=[types.Part.from_text(
                            text=f"Explain {last_user} in simple terms for a Python learner."
                        )]
                    ))

                    response = generate_with_retry(contents)
                    answer = response.text
                    st.markdown(answer)
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                except Exception as e:
                    # Remove the user message so a failed turn can be retried cleanly
                    st.session_state.messages.pop()
                    st.error(f"Error: {e}")

# Progress tracking
st.markdown("---")
st.markdown("## 📊 Learning Progress")
completed_modules = st.session_state.get('completed_modules', [])
st.write(f"Completed modules: {len(completed_modules)}/{len(modules)}")
