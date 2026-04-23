# Social-to-Lead Agentic Workflow

An agentic conversational workflow that converts social media product interest into qualified SaaS leads.
The project simulates AutoStream, an automated video editing product, using LangGraph, LangChain, FAISS, Gemini, and a local RAG knowledge base.

## Features

- Intent classification for greetings, inquiries, acknowledgements, and high-intent buying signals
- RAG-based answers from a local AutoStream knowledge base
- Multi-turn conversation memory with LangGraph state
- Context-aware follow-up handling for plan recommendations and sign-up requests
- Lead capture flow for name, email, and content platform
- Mock lead capture tool that runs only after required details are collected
- Local fallback responses when the Gemini API key is not configured

## Setup

1. Create and activate a virtual environment:

```bash
python -m venv venv
venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Create a `.env` file in the project root:

```env
GEMINI_API_KEY=
```

The `.env` file is ignored by Git and should never be committed.

## Run

Start the CLI agent from the project root:

```bash
python main.py
```

Type a message at the `You:` prompt. Use `exit` or `quit` to stop the conversation.

## Architecture

The workflow is built with LangGraph and uses a shared `AgentState` object to persist conversation messages, user input, intent, retrieved context, lead fields, and lead capture status. Each user turn enters an intent node, where deterministic rules and an optional Gemini classifier identify whether the message is a greeting, inquiry, acknowledgement, or high-intent buying signal. Inquiry messages are routed through a RAG node that retrieves relevant AutoStream pricing, feature, and policy information from `data/knowledge.json` using FAISS and local keyword embeddings. A response node then uses Gemini when `GEMINI_API_KEY` is available, falling back to structured local responses when it is not. High-intent messages enter a lead collection path that gathers name, email, and platform one field at a time. The mock lead capture tool is only invoked after all required fields are present, keeping tool execution controlled and predictable.

## WhatsApp Webhook

In a WhatsApp deployment, Twilio or the Meta WhatsApp API would forward incoming messages to a backend webhook. The webhook would extract the message text, pass it into this LangGraph agent, receive the generated response, and send that response back to the user through the WhatsApp API.

## Example Conversation

```text
User: Hi
Agent: Hi! I can help you with AutoStream pricing, features, or getting started.

User: Tell me pricing
Agent: Basic Plan costs $29/month and includes 10 videos per month, 720p resolution.
Agent: Pro Plan costs $79/month and includes Unlimited videos, 4K resolution, AI captions.

User: Which one is best?
Agent: I'd recommend Pro Plan because it includes Unlimited videos, 4K resolution, AI captions. It is the stronger fit if you want higher output volume or more polished videos.

User: How can I have one?
Agent: Great choice! I'll help you get started. Could I have your name?

User: Swastik
Agent: Thanks! Please provide your email.

User: swastik@gmail.com
Agent: Got it! Which platform do you create content on? (YouTube, Instagram, etc.)

User: YouTube
Agent: You're all set! I've registered your interest. Our team will reach out soon.
```
