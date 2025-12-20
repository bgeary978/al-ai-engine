import os
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv 

load_dotenv(PROJECT_ROOT / ".env")  

from crewai import Agent, Task, Crew, LLM 
from tools.al_tools import valuation_tool

CREW_VERBOSE = os.getenv("CREW_VERBOSE", "0").lower() in ("1", "true", "yes") 

# LiteLLM/CrewAI OpenAI-compatible providers expect a single "openai/<model>" prefix.
GROQ_MODEL = "openai/gpt-oss-120b"
cloud_llm = LLM(
    model=f"openai/{GROQ_MODEL}",
    base_url="https://api.groq.com/openai/v1",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.1,
)


def build_valuation_crew(prop: dict) -> Crew:
    valuation_agent = Agent(
        role="Property Valuation Analyst",
        goal=(
            "Determine whether a property's asking price is fair, overvalued or "
            "undervalued compared with the ML valuation model, using only the tool."
        ),
        backstory=(
            "You are a careful Irish property valuation analyst. You never "
            "estimate prices yourself. You call the Property Valuation Checker "
            "tool and explain its results accurately."
        ),
        tools=[valuation_tool],
        llm=cloud_llm,
        allow_delegation=False,
        verbose=CREW_VERBOSE,
    )

    task = Task(
        description=(
            "Assess this property by calling the Property Valuation Checker tool "
            "exactly once with these exact values:\n"
            f"- property_type: {prop['property_type']}\n"
            f"- county: {prop['county']}\n"
            f"- ber_rating: {prop['ber_rating']}\n"
            f"- number_of_bedrooms: {prop['number_of_bedrooms']}\n"
            f"- number_of_bathrooms: {prop['number_of_bathrooms']}\n"
            f"- property_size: {prop['property_size']}\n"
            f"- area_grouped: {prop['area_grouped']}\n"
            f"- asking_price: {prop['asking_price']}\n"
            f"- requested_loan_amount: {prop['requested_loan_amount']}\n\n"
            "Do NOT estimate or calculate any figure yourself. Report only "
            "numbers returned by the tool."
        ),
        expected_output=(
            "Return ONLY a JSON object with these keys: predicted_value, "
            "asking_price, percentage_difference, overvalued, undervalued, "
            "verified_ltv, conservative_ltv (all copied exactly from the tool "
            "output) and summary (one plain-English sentence saying whether the "
            "asking price is fair, overvalued or undervalued and by how much, "
            "plus the verified LTV). No text outside the JSON."
        ),
        agent=valuation_agent,
    )

    return Crew(
        agents=[valuation_agent],
        tasks=[task],
        verbose=CREW_VERBOSE,
        memory=False,
        cache=False,
    )
