# RUN - AI Agentic Assistant

A powerful Python-based AI assistant that uses Large Language Models (LLMs) to understand code and perform actions through tool calls.

## Features

- **Autonomous Agent**: Capable of reasoning and executing tasks.
- **Tool Integration**: Built-in support for Reading files, Writing files, and executing Bash commands.
- **LLM Powered**: Compatible with OpenAI-compatible APIs (like Hugging Face).

## Getting Started

### Prerequisites

1. Ensure you have `uv` installed locally.
2. Set up your environment variables in a `.env` file:
   - `HF_TOKEN`: Your API token.
   - `HF_BASE_URL`: (Optional) Custom API base URL.

### Running the Assistant

Execute the following command to start the assistant:

```sh
./run.sh -p "Your prompt here"
```

## How it Works

The assistant follows an agent loop:
1. Receives a user prompt.
2. Interacts with the LLM to determine the next best action.
3. Executes tool calls (Read/Write/Bash) and provides results back to the LLM.
4. Continues until the task is complete or the LLM provides a final response.
