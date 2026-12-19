from langchain.agents import create_agent
from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver


from config import settings

TASKS = {1: {"title": "Подготовить отчёт", "done": False}}


@tool
def list_tasks() -> str:
    """Возвращает список всех задач пользователя."""
    return "\n".join(
        f"{i}. [{'x' if t['done'] else ' '}] {t['title']}" for i, t in TASKS.items()
    ) or "Задач нет"


@tool
def add_task(title: str) -> str:
    """Создаёт новую задачу с указанным названием."""
    task_id = max(TASKS, default=0) + 1
    TASKS[task_id] = {"title": title, "done": False}
    return f"Создана задача {task_id}: {title}"


@tool
def complete_task(task_id: int) -> str:
    """Отмечает задачу с указанным ID как выполненную."""
    TASKS[task_id]["done"] = True
    return f"Задача {task_id} выполнена"


@wrap_tool_call
def handle_tool_errors(request, handler):
    try:
        return handler(request)
    except Exception as e:
        return ToolMessage(
            content=f"Ошибка инструмента: {e!r}. Проверь аргументы.",
            tool_call_id=request.tool_call["id"],
        )


model = ChatOpenAI(
    model=settings.model_name,
    base_url=settings.base_url,
    api_key=settings.api_key,
)

agent = create_agent(
    model=model,
    tools=[list_tasks, add_task, complete_task],
    system_prompt="Ты — помощник по задачам. Отвечай коротко.",
    middleware=[handle_tool_errors],
)

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Отметь задачу 42 выполненной, а потом задачу 1"}]}
)

print(result["messages"][-1].content)

memo_agent = create_agent(
    model=model,
    tools=[add_task],
    system_prompt="Ты — помощник по задачам. Отвечай коротко.",
    checkpointer=InMemorySaver(),
)

config = {"configurable": {"thread_id": "alex-1"}}


def ask(text, config):
    result = memo_agent.invoke({"messages": [{"role": "user", "content": text}]}, config)
    return result["messages"][-1].content


print("1:", ask("Меня зовут Вова. Добавь задачу «Записать урок»", config))
print("2:", ask("Как меня зовут и какую задачу ты добавил?", config))
print("3:", ask("Как меня зовут?", {"configurable": {"thread_id": "other"}}))