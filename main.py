# main.py 4.0

import os
from dotenv import load_dotenv

# LangChain Imports
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain.agents import AgentExecutor, Tool, create_react_agent

# Import tool functions
from src.tools import search_the_web, scrape_website_text

# Load environment variables from .env file
load_dotenv()

# --- 1. Initialize LLM ---
# The core reasoning engine for the agent.
# Temperature is set to 0 for deterministic and predictable behavior.
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

# --- 2. Define Tools ---
# Create a list of tools for the agent. Each tool needs a name and description
# so the LLM knows when to use it.
tools = [
    Tool(
        name="web_search",
        func=search_the_web,
        description="Searches the web for information. Use this to find companies or initial leads."
    ),
    Tool(
        name="scrape_website_text",
        func=scrape_website_text,
        description="Scrapes the text content from a given URL. Use this to get details from a company's website."
    ),
    Tool(
        name="draft_email",
        func=lambda contact_name, company_name, product_description: llm.invoke(
            f"Draft a friendly but professional sales outreach email. "
            f"My Product: {product_description}. "
            f"Contact: {contact_name} at {company_name}. "
            f"The email must be concise, personalized, and end with a clear call to action."
        ).content,
        description="Drafts a personalized outreach email to a contact. Use this as the final step."
    )
]

# --- 3. Create the Prompt Template ---
# This version removes the XML tags and uses a clearer step-by-step 
# instruction set that is less prone to misinterpretation by the model.

# --- 3. Create the Prompt Template ---
prompt_template = """
You are a helpful Sales Development Representative (SDR) assistant.
Your goal is to find ONE qualified lead and draft an outreach email.
You must follow these instructions exactly.

**Instructions for your response format:**

**Step 1: Reason about your next action.**
Thought: Your private reasoning on what to do next to achieve your goal.

**Step 2: Take action using a tool.**
Action: The name of the tool to use, which must be one of [{tool_names}].
Action Input: The input for the tool.

**(After you use a tool, you will receive an Observation from the system)**

**To give your final answer, you MUST use this format:**

Thought: I have completed all necessary steps and have the final answer.
Final Answer:
Lead Found: [Name of the contact]
Company: [Name of the company]
Email Draft:
[The full text of the email you drafted]

**Your Available Tools:**
{tools}

Begin!

User's Request: {input}
{agent_scratchpad}
"""

prompt = PromptTemplate.from_template(prompt_template)


# --- 4. Create the Agent ---
# `create_react_agent` binds the LLM, tools, and prompt together.
agent = create_react_agent(llm, tools, prompt)

# `AgentExecutor` runs the agent's reasoning loop (Thought -> Action -> Observation).
# `verbose=True` shows this process in the terminal.
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)


# --- 5. Run the Agent ---
if __name__ == '__main__':
    product_description = "AI-powered logistics optimization software for trucking companies."
    target_profile = "Find one logistics manager at a mid-sized manufacturing company in Mexico and draft an outreach email."
    
    user_input = f"My Product: {product_description}\nMy Target: {target_profile}"
    
    agent_executor.invoke({"input": user_input})
