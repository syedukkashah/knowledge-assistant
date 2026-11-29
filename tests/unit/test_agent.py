import asyncio
import copy
from types import SimpleNamespace as NS
import pytest
from client.agent import Agent, final_issues, normalize_message


def tool(name, properties, required=()):
    return NS(name=name, description=name, input_schema={"type": "object", "properties": properties,
                                                        "required": list(required)})


TOOLS = [tool("search", {"query": {"type": "string"}, "top_k": {"type": "integer", "minimum": 1, "maximum": 10}}, ["query"]),
         tool("list_documents", {}), tool("get_document", {"name": {"type": "string"}}, ["name"])]


def test_named_cafe_cat_permission_cannot_be_repaired_by_later_disclaimer():
    context = ["source: faq.txt\nDogs are welcome on the terrace. Assistance animals welcome anywhere."]
    contradiction = ("The Wandering Kettle allows cats to sit outside [faq.txt]. "
                     "Ordinary pet-cat permission is not established by the evidence.")
    assert any("Remove affirmative cat permission" in issue for issue in
               final_issues("Can I sit outside with my cat?", contradiction, context))
    uncertainty = "It is unknown whether the cafe allows cats outside; only dogs are documented [faq.txt]."
    assert final_issues("Can I sit outside with my cat?", uncertainty, context) == []


def action(name, args):
    return {"function": {"name": name, "arguments": args}}


def response(*calls, content=""):
    return {"message": {"role": "assistant", "content": content, "tool_calls": list(calls), "thinking": "PRIVATE OMIT"}}


class Model:
    def __init__(self, responses):
        self.responses, self.history = iter(responses), []

    async def chat(self, **kwargs):
        self.history.append(copy.deepcopy(kwargs))
        return next(self.responses)


class Session:
    def __init__(self, failures=None):
        self.calls, self.failures = [], list(failures or [])

    async def call_tool(self, name, args):
        self.calls.append((name, args))
        if self.failures:
            error = self.failures.pop(0)
            if isinstance(error, Exception):
                raise error
            if error == "timeout":
                await asyncio.sleep(1)
            if error == "mcp":
                return NS(is_error=True, content=[NS(type="text", text="failed")])
        text = "faq.txt\nallergens.txt" if name == "list_documents" else "source: faq.txt\nDogs on terrace."
        return NS(is_error=False, content=[NS(type="text", text=text), NS(type="text", text="Second block")])


async def test_dependent_history_uses_observed_filename_then_final():
    class Dependent(Model):
        async def chat(self, **kwargs):
            if len(self.history) == 1:
                observed = next(m for m in reversed(kwargs["messages"]) if m["role"] == "tool")["content"].splitlines()[0]
                assert observed == "faq.txt"
                self.responses = iter([response(action("get_document", {"name": observed})), response(content="Dogs use terrace [faq.txt].")])
            return await super().chat(**kwargs)
    model = Dependent([response(action("list_documents", {}))])
    session = Session()
    result = await Agent(session, model, TOOLS).run("Find the available animal document and explain it")
    assert result.status == "final" and result.iterations == 3
    assert session.calls == [("list_documents", {}), ("get_document", {"name": "faq.txt"})]
    assert [m["role"] for m in result.messages] == ["system", "user", "assistant", "tool", "user", "assistant", "tool", "user", "assistant"]
    assert "Second block" in result.messages[6]["content"]
    assert "PRIVATE OMIT" not in str(result)


async def test_multiple_calls_preserved_and_single_supported_stop():
    model = Model([response(action("search", {"query": "dogs"}), action("get_document", {"name": "faq.txt"})),
                   response(content="Terrace [faq.txt].")])
    result = await Agent(Session(), model, TOOLS).run("dogs")
    assert result.status == "final" and result.tool_calls == 2
    assert len(result.messages[2]["tool_calls"]) == 2
    assert [m["role"] for m in result.messages[3:5]] == ["tool", "tool"]
    model = Model([response(action("search", {"query": "dogs"})), response(content="Terrace [faq.txt].")])
    result = await Agent(Session(), model, TOOLS).run("dogs")
    assert result.status == "final" and result.tool_calls == 1 and result.iterations == 2


@pytest.mark.parametrize("bad", [action("unknown", {}), action("search", {"query": ""}),
    action("search", {"query": "dogs", "top_k": 99}), action("search", {"query": "dogs", "top_k": True}),
    action("get_document", {}), action("search", "{broken"), action("search", {"query": "dogs", "extra": 1})])
async def test_invalid_request_is_observed_and_model_can_correct(bad):
    session = Session()
    model = Model([response(bad), response(action("search", {"query": "dogs"})), response(content="Terrace [faq.txt].")])
    result = await Agent(session, model, TOOLS).run("dogs")
    assert result.status == "final" and len(session.calls) == 1
    assert result.trace[1]["error"]


@pytest.mark.parametrize("failure", [RuntimeError("offline"), "mcp", "timeout"])
async def test_tool_errors_are_bounded_observations(failure):
    model = Model([response(action("search", {"query": "dogs"})), response(action("get_document", {"name": "faq.txt"})),
                   response(content="Terrace [faq.txt].")])
    result = await Agent(Session([failure]), model, TOOLS, tool_timeout=.01).run("dogs")
    assert result.status == "final" and result.trace[1]["error"]


async def test_repetition_step_and_tool_budgets_and_empty_final():
    repeated = [response(action("search", {"query": "dogs"}))] * 5
    result = await Agent(Session(), Model(repeated), TOOLS).run("dogs")
    assert result.stop_reason == "repeated_call" and result.status == "incomplete"
    result = await Agent(Session(), Model([response(content="")]*3), TOOLS, max_steps=2).run("dogs")
    assert result.stop_reason == "step_budget"
    result = await Agent(Session(), Model([response(action("search", {"query": "dogs"}), action("list_documents", {}))]),
                         TOOLS, max_tool_calls=1).run("dogs")
    assert result.stop_reason == "tool_budget"
    assert len([m for m in result.messages if m["role"] == "tool"]) == 2


async def test_unsupported_direct_answer_and_hallucinated_citation_repaired():
    model = Model([response(content="Yes!"), response(action("search", {"query": "dogs"})),
                   response(content="Yes [invented.txt]."), response(content="Terrace [faq.txt].")])
    result = await Agent(Session(), model, TOOLS).run("dogs")
    assert result.status == "final" and result.iterations == 4


async def test_citation_only_is_not_a_substantive_answer():
    model = Model([response(action("search", {"query": "dogs"})), response(content="[faq.txt]"),
                   response(content="Dogs use the terrace [Source: faq.txt].")])
    result = await Agent(Session(), model, TOOLS).run("dogs")
    assert result.status == "final" and result.iterations == 3
    assert any(e["event"] == "repair" for e in result.trace)


def test_invented_last_order_clock_time_is_rejected():
    observations = ["source: hours_access.txt\nSunday: 9:00 to 17:00. Last order is fifteen minutes before closing."]
    assert final_issues("Sunday closing and last order?", "17:00 closing, 16:30 last order [hours_access.txt].", observations)
    assert final_issues("Sunday closing and last order?", "17:00 closing; last order fifteen minutes before [hours_access.txt].", observations) == []
    assert final_issues("Sunday closing and last order?", "17:00 closing; last order fifteen minutes before, calculated as 16:45 [hours_access.txt].", observations) == []
    assert final_issues("Sunday closing and last order?", "Sunday closes 17:00; last order 16:45 [Source: hours_access.txt].", observations) == []


async def test_filename_inventory_is_not_evidence_for_cafe_facts():
    model = Model([response(action("list_documents", {})), response(content="Animal policy [faq.txt]."),
                   response(action("get_document", {"name": "faq.txt"})), response(content="Retrieved information [faq.txt].")])
    result = await Agent(Session(), model, TOOLS).run("What animal policies are available?")
    assert result.status == "final" and result.iterations == 4
    assert any(e["event"] == "repair" and e["iteration"] == 2 for e in result.trace)
    assert result.sources == ["faq.txt"]  # allergens.txt was listed but never read


async def test_model_timeout_and_one_shot_no_evidence_stop():
    class Slow:
        async def chat(self, **kwargs):
            await asyncio.sleep(1)
    result = await Agent(Session(), Slow(), TOOLS, timeout=.01).run("dogs")
    assert result.status == "incomplete" and result.stop_reason == "model_error"
    result = await Agent(Session(), Model([response(content="made up")]), TOOLS).run("dogs", one_shot=True)
    assert result.status == "incomplete" and result.stop_reason == "one_shot_ungrounded_final"


async def test_one_shot_keeps_all_requests_but_executes_one_then_requires_answer():
    session = Session()
    model = Model([response(action("search", {"query": "dogs"}), action("list_documents", {})),
                   response(content="Dogs use the terrace [faq.txt].")])
    result = await Agent(session, model, TOOLS).run("dogs", one_shot=True)
    assert result.status == "final" and len(session.calls) == 1
    assert len(result.messages[2]["tool_calls"]) == 2
    assert len([m for m in result.messages if m["role"] == "tool"]) == 2
    assert "tools" not in model.history[1]
    assert "No more tools" in model.history[1]["messages"][-1]["content"]


def test_cat_and_allergy_final_checks_flag_missing_qualifiers():
    question = "Can I bring my cat and what allergy considerations matter?"
    observations = ["source: allergens.txt\nDogs welcome on terrace. One preparation surface; cannot promise free of traces."]
    assert len(final_issues(question, "You can sit outside [faq.txt].", observations)) == 3
    assert final_issues(question, "Cats are not specified; confirm. Shared preparation means no promise of freedom from traces [faq.txt].", observations) == []
    assert final_issues("cat policy", "No mention of cats in the source [faq.txt].", ["Dogs on terrace."]) == []
    issues = final_issues("allergy considerations", "Nut traces [allergens.txt].", ["source: allergens.txt\nNUTS\nPastry case traces."])
    assert any("complete observed allergy source" in issue for issue in issues)
    assert any("food-menu part" in i for i in final_issues("what food options and allergy considerations?", "Unknown [faq.txt].", ["source: faq.txt\nDogs on terrace."]))
    assert any("possible cross-contact" in i for i in final_issues("allergy considerations", "There are trace allergens in all items.", observations))
    assert any("affirmative cat permission" in i for i in final_issues("Can I visit with my cat?", "Yes, you can sit outside with your cat. Cat permission is not specified [faq.txt].", ["source: faq.txt\nDogs on terrace."]))
    assert final_issues("Can I visit with my cat?", "I cannot confirm cat permission. Dogs are welcome on the terrace [faq.txt].", ["source: faq.txt\nDogs on terrace."]) == []
    assert any("variable soup is dairy-free" in i for i in final_issues("allergy considerations", "The rice porridge and soup of the day contain no dairy.", observations))


async def test_generation_truncation_cannot_be_a_supported_final():
    truncated = response(content="Terrace [faq.txt].")
    truncated["done_reason"] = "length"
    model = Model([response(action("search", {"query": "dogs"})), truncated])
    result = await Agent(Session(), model, TOOLS).run("dogs")
    assert result.status == "incomplete" and result.stop_reason == "generation_limit"
    assert result.messages[-1]["content"] == ""


async def test_transport_failure_stops_and_accounts_for_all_requested_calls():
    session = Session([ConnectionError("server closed")])
    model = Model([response(action("search", {"query": "dogs"}), action("list_documents", {}))])
    result = await Agent(session, model, TOOLS).run("dogs")
    assert result.stop_reason == "connection_error" and result.status == "incomplete"
    assert len(session.calls) == 1
    assert len([m for m in result.messages if m["role"] == "tool"]) == 2


async def test_repeated_call_stop_does_not_execute_later_requests_in_same_turn():
    session = Session()
    repeated = response(action("search", {"query": "dogs"}))
    final_requests = response(action("search", {"query": "dogs"}), action("list_documents", {}))
    result = await Agent(session, Model([repeated, repeated, final_requests]), TOOLS).run("dogs")
    assert result.stop_reason == "repeated_call" and len(session.calls) == 2
    assert [m["tool_name"] for m in result.messages if m["role"] == "tool"][-2:] == ["search", "list_documents"]
    assert "not executed" in result.messages[-1]["content"]


def test_reasoning_leaks_are_removed_before_history_or_trace():
    message, _ = normalize_message(response(action("list_documents", {}), content="PREFACE OMIT"))
    assert message["content"] == ""
    message, _ = normalize_message(response(content="<think>OMIT PLACEHOLDER</think>Visible answer [faq.txt]."))
    assert message["content"] == "Visible answer [faq.txt]."
    assert "OMIT" not in str(message)
    message, _ = normalize_message(response(content="OMIT PREFIX</think>Visible final."))
    assert message["content"] == "Visible final."
    message, _ = normalize_message(response(content="<think>UNFINISHED PLACEHOLDER"))
    assert message["content"] == ""
