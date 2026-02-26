import argparse
import os
import json
import sys
import subprocess
import httpx
import hashlib
from dotenv import load_dotenv
from openai import OpenAI

# Load environment variables from .env file
load_dotenv()

# Configuration for Hugging Face API
API_KEY = os.getenv("HF_TOKEN")
BASE_URL = os.getenv("HF_BASE_URL", default="https://router.huggingface.co/v1/")
SSL_VERIFY = os.getenv("SSL_VERIFY", default="true").lower() == "true"

def extract_json(text):
    """
    Parses balanced JSON objects embedded within a string.
    Useful for capturing tool calls when the model doesn't use the structured API.
    """
    results = []
    stack = []
    start = -1
    for i, char in enumerate(text):
        if char == '{':
            if not stack:
                start = i
            stack.append('{')
        elif char == '}':
            if stack:
                stack.pop()
                if not stack:
                    try:
                        obj = json.loads(text[start:i+1])
                        results.append(obj)
                    except json.JSONDecodeError:
                        pass
    return results

def execute_read(file_path):
    """Reads and returns the content of a specified file."""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except FileNotFoundError:
        return f"Error: File '{file_path}' not found."
    except Exception as e:
        return f"Error reading file: {str(e)}"

def execute_write(file_path, content):
    """Writes the provided content to a specified file."""
    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        return f"Successfully wrote to {file_path}"
    except Exception as e:
        return f"Error writing to file: {str(e)}"

def execute_bash(command):
    """Executes a shell command and returns the output or error."""
    try:
        process = subprocess.run(command, shell=True, check=True, capture_output=True)
        return process.stdout.decode()
    except subprocess.CalledProcessError as e:
        return e.stderr.decode()
    except Exception as e:
        return str(e)

def main():
    parser = argparse.ArgumentParser(description="AI Agentic Assistant")
    parser.add_argument("-p", "--prompt", required=True, help="The user prompt to process")
    args = parser.parse_args()

    if not API_KEY:
        print("Error: HF_TOKEN environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    # Initialize the OpenAI client with Hugging Face base URL
    http_client = httpx.Client(verify=SSL_VERIFY)
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL, http_client=http_client)

    model = "meta-llama/Llama-3.1-8B-Instruct"
    system_prompt = (
        "You are an AI assistant with access to three tools: Read, Write, and Bash.\n"
        "1. Read(file_path): Reads the contents of a file.\n"
        "2. Write(file_path, content): Writes content to a file.\n"
        "3. Bash(command): Executes a shell command.\n\n"
        "Rules:\n"
        "- NEVER output multiple tool calls at once. One tool call per turn.\n"
        "- NEVER guess the content of a file. You MUST call Read and WAIT for the response.\n"
        "- ALWAYS use the tool_calls field if possible. Fallback to JSON in content if necessary.\n"
        "- Be concise. No explanations.\n"
        "- Current working directory is the project root."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": args.prompt}
    ]

    tools = [
        {"type": "function", "function": {"name": "Read", "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}}, "required": ["file_path"]}}},
        {"type": "function", "function": {"name": "Write", "parameters": {"type": "object", "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}}, "required": ["file_path", "content"]}}},
        {"type": "function", "function": {"name": "Bash", "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}}
    ]

    while True:
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=tools
            )
        except Exception as e:
            print(f"API Error: {str(e)}", file=sys.stderr)
            break
        
        msg = response.choices[0].message
        
        # Append assistant response to message history
        assistant_msg = {"role": "assistant", "content": msg.content or ""}
        if msg.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id, 
                    "type": "function", 
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments}
                } for tc in msg.tool_calls
            ]
        messages.append(assistant_msg)

        processed_tool = False
        
        # Handle structured tool calls
        if msg.tool_calls:
            tc = msg.tool_calls[0] # Process first tool call
            name = tc.function.name
            try:
                args_dict = json.loads(tc.function.arguments)
            except json.JSONDecodeError:
                args_dict = {}
            
            print(f"Executing {name}...", file=sys.stderr)
            if name == "Read":
                result = execute_read(args_dict.get("file_path"))
            elif name == "Write":
                result = execute_write(args_dict.get("file_path"), args_dict.get("content"))
            elif name == "Bash":
                result = execute_bash(args_dict.get("command"))
            else:
                result = f"Error: Unknown tool {name}"
            
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
            processed_tool = True
            
        # Fallback: Handle JSON embedded in content
        elif "{" in (msg.content or ""):
            objs = extract_json(msg.content)
            if objs:
                obj = objs[0] # Process first extracted object
                name = obj.get("name")
                args_dict = obj.get("arguments", {}) or obj.get("parameters", {})
                
                if name in ["Read", "Write", "Bash"]:
                    dummy_id = f"call_{hashlib.md5(json.dumps(obj).encode()).hexdigest()[:8]}"
                    print(f"Executing fallback {name}...", file=sys.stderr)
                    
                    if name == "Read":
                        result = execute_read(args_dict.get("file_path"))
                    elif name == "Write":
                        result = execute_write(args_dict.get("file_path"), args_dict.get("content"))
                    elif name == "Bash":
                        result = execute_bash(args_dict.get("command"))
                    else:
                        result = f"Error: Unknown tool {name}"
                        
                    messages.append({"role": "tool", "tool_call_id": dummy_id, "content": result})
                    processed_tool = True

        if processed_tool:
            continue # Continue loop to get next LLM response
            
        # Display final response if no tools were called
        if msg.content:
            print(msg.content)
        break

if __name__ == "__main__":
    main()