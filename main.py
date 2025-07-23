# main.py 2.0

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
# This master prompt includes instructions, tool descriptions, and a "one-shot" example
# to guide the agent's reasoning process effectively. XML-style tags are used for robustness.
prompt_template = """
You are a helpful Sales Development Representative (SDR) assistant.
Your goal is to find one qualified lead based on the user's request and draft a personalized outreach email.
Only use a tool if necessary. If you cannot find a suitable lead, state that clearly.

<tools>
{tools}
</tools>

The names of the tools you can use are: {tool_names}

To use a tool, you must use the following format, keeping your thoughts concise:
<thought>
I need to use a tool to find information.
</thought>
<action>
<tool_name>Name of the tool to use</tool_name>
<tool_input>The input for the tool</tool_input>
</action>

After an action, you will receive an observation. Here is an example:

<thought>
I need to find manufacturing companies in Mexico. I will use the web_search tool.
</thought>
<action>
<tool_name>web_search</tool_name>
<tool_input>mid-sized manufacturing companies in Mexico</tool_input>
</action>
<observation>
1. Title: Top Manufacturing Companies in Mexico 2025...
   URL: https://example.com/top-companies
   Snippet: A list of the top 10 manufacturing companies...
</observation>

When you have found a lead and drafted the email, you must use the format below.
Do not use a tool if you are ready to give the final answer.


<final_answer>
Lead Found: [Name of the contact]
Company: [Name of the company]
Email Draft:
[The full text of the email you drafted]
</final_answer>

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
