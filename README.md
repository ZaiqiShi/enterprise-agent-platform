# Enterprise Agent Platform

一个从零构建的企业级 AI Agent 学习项目。

项目采用渐进式架构演进方式，从原生 Python LLM
应用开始，逐步扩展到高并发后端、RAG、Agent Runtime、
分布式任务系统和大模型部署。

## Current Stage

V1: Native Python LLM Application

Package Version: 0.1.0

## Technology Stack

- Python 3.11
- uv
- HTTPX
- python-dotenv
- unittest
- Git
- Alibaba Cloud Bailian
- Qwen4-Max

## Features

- Secure project-level configuration
- OpenAI-compatible LLM client
- Multi-turn conversation
- Sliding-window conversation memory
- Context size estimation and history trimming
- SSE streaming response
- Token usage tracking
- Response latency tracking
- Structured JSONL logging
- Request ID correlation
- Log rotation
- Bounded retry
- Exponential backoff and full jitter
- Unit and integration tests

## Architecture

    User
      |
    main.py
      |
    CLI Orchestrator
      |
      +-- Configuration
      +-- Conversation Memory
      +-- Context Budget
      +-- Observability
      |
    Retry Controller
      |
    Streaming Adapter
      |
    HTTPX Client / SSE Parser
      |
    Qwen API

The non-streaming LLM client is also retained.

## Project Structure

    enterprise-agent-platform/
    ├── agent_platform/
    │   ├── __init__.py
    │   ├── cli.py
    │   ├── config.py
    │   ├── observability.py
    │   ├── llm/
    │   │   ├── __init__.py
    │   │   ├── client.py
    │   │   ├── models.py
    │   │   ├── retry.py
    │   │   ├── sse.py
    │   │   └── streaming.py
    │   └── memory/
    │       ├── __init__.py
    │       ├── budget.py
    │       └── conversation.py
    ├── tests/
    ├── logs/
    ├── .env.example
    ├── .gitignore
    ├── .python-version
    ├── main.py
    ├── pyproject.toml
    ├── uv.lock
    └── README.md

## Quick Start

Enter the project directory and initialize the
learning workspace environment:

    source ../../setup.sh
    uv sync --locked

Create a private configuration file if absent:

    test -e .env || (umask 077; cp .env.example .env)
    chmod 600 .env
    nano .env

Configure the API key, model name and the trusted
provider endpoint for your Alibaba Cloud region.

The example endpoint in .env.example is a placeholder.
Never send a real API key to an untrusted endpoint.

Do not commit .env or expose API keys in logs.

Run the application:

    uv run --locked python main.py

## CLI Commands

- /history: Show the number of stored conversation turns.
- /clear: Clear conversation history.
- /exit: Exit the application.

## Context Management

The default memory stores the latest five completed
conversation turns.

The request input is limited by an estimated budget
of 6000 units based on UTF-8 bytes and message overhead.

These estimated units are not actual model tokens.

## Observability

Runtime logs are written to:

    logs/agent.jsonl

Each business request has a unique request ID.

Supported events:

- request_started
- request_succeeded
- request_failed
- request_cancelled
- request_retry

Logs contain selected request metadata, latency and
token usage. API keys and raw conversation content
are not intentionally recorded.

The log rotation threshold is 1 MiB, with three
backup files.

## Retry Policy

- Maximum attempts: 3
- Base backoff delay: 0.5 seconds
- Maximum single retry delay: 8 seconds
- Full jitter
- Respect supported Retry-After values
- No automatic retry after stream events are emitted

Only selected connection failures and HTTP 429
responses are eligible for automatic streaming retries.

## Testing

Run all tests:

    uv run --locked python -m unittest discover -s tests -v

Automated tests use mock configuration and network
responses, avoiding real model API charges.

## Known Limitations

- Synchronous CLI application.
- No persistent conversation storage.
- Context budget is an approximation, not a tokenizer.
- No explicit model output token budget.
- No global request deadline.
- No multi-process-safe log rotation.
- No distributed tracing or metrics export.
- No tool calling, planning or Agent execution loop.
- No RAG or multi-agent orchestration yet.

## Roadmap

V2: FastAPI and asynchronous backend services.

V3: Multi-user support, databases, Redis and authentication.

V4: Docker, Docker Compose and Nginx.

V5-V6: Basic and advanced RAG.

V7-V8: Agent runtime, tools, LangGraph, MCP and Skills.

V9: Distributed task processing and middleware.

V10: Local LLM deployment and inference optimization.

V11: Kubernetes, monitoring and CI/CD.

V12: LLM training and fine-tuning.
