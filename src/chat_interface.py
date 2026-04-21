"""Terminal chat interface for the chatbot agent."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.status import Status

from src.graph import trim_to_conversation_turns


class TerminalChat:
    """Interactive terminal chat loop."""

    def __init__(self, agent, verbose=False):
        self.agent = agent
        self.state = {"messages": []}
        self.console = Console()
        self.verbose = verbose

    def _invoke_verbose(self):
        """Stream the agent, print each step, and return final state."""
        tool_call_count = 0
        all_new_messages = []

        for chunk in self.agent.stream(self.state, stream_mode="updates"):
            for node_name, update in chunk.items():
                messages = update.get("messages", [])
                for msg in messages:
                    all_new_messages.append(msg)

                    if isinstance(msg, AIMessage) and msg.name == "query_planner":
                        plan_text = msg.content.replace("[RESEARCH PLAN]\n", "")
                        self.console.print(Panel(
                            plan_text,
                            title="[bold yellow]Query Planner[/bold yellow]",
                            border_style="yellow",
                            expand=False,
                        ))

                    elif isinstance(msg, AIMessage) and msg.tool_calls:
                        for tc in msg.tool_calls:
                            tool_call_count += 1
                            args_str = ", ".join(
                                f"{k}={repr(v)[:100]}"
                                for k, v in tc["args"].items()
                            )
                            self.console.print(
                                f"  [bold magenta]Tool #{tool_call_count}:[/bold magenta] "
                                f"[cyan]{tc['name']}[/cyan]({args_str})"
                            )

                    elif isinstance(msg, ToolMessage):
                        content = msg.content or ""
                        preview = content[:200]
                        if len(content) > 200:
                            preview += f"... ({len(content)} chars total)"
                        self.console.print(f"  [dim]  → {preview}[/dim]")

                    elif isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                        pass  # Final answer — printed below

        self.console.print(
            f"\n[bold yellow]Total tool calls: {tool_call_count}[/bold yellow]"
        )

        # Build updated state — trim tool trace before persisting
        result_messages = list(self.state["messages"]) + all_new_messages
        self.state = {"messages": trim_to_conversation_turns(result_messages)}

        # Print final answer
        final_msg = result_messages[-1]
        self.console.print("\n[bold green]Agent:[/bold green]")
        if isinstance(final_msg, AIMessage) and final_msg.content:
            self.console.print(Markdown(final_msg.content))
        self.console.print()

    def _invoke_quiet(self):
        """Invoke the agent silently and print only the answer."""
        with Status("Thinking...", console=self.console, spinner="dots"):
            result = self.agent.invoke(self.state)
        self.state = {"messages": trim_to_conversation_turns(result["messages"])}

        ai_message = result["messages"][-1]
        self.console.print("\n[bold green]Agent:[/bold green]")
        self.console.print(Markdown(ai_message.content))
        self.console.print()

    def run(self):
        """Main chat loop."""
        mode = "verbose" if self.verbose else "quiet"
        self.console.print(
            "\n[bold cyan]Northstar Signal Assistant[/bold cyan]",
            highlight=False,
        )
        self.console.print(
            f"[dim]Mode: {mode}. "
            "Type 'quit' to exit, 'clear' to reset, 'verbose' to toggle.[/dim]\n"
        )

        while True:
            try:
                user_input = self.console.input("[bold cyan]You:[/bold cyan] ")
            except (EOFError, KeyboardInterrupt):
                self.console.print("\n[dim]Goodbye.[/dim]")
                break

            stripped = user_input.strip()
            if not stripped:
                continue
            if stripped.lower() in ("quit", "exit"):
                self.console.print("[dim]Goodbye.[/dim]")
                break
            if stripped.lower() == "clear":
                self.state = {"messages": []}
                self.console.print("[dim]Conversation cleared.[/dim]\n")
                continue
            if stripped.lower() == "verbose":
                self.verbose = not self.verbose
                status = "ON" if self.verbose else "OFF"
                self.console.print(f"[dim]Verbose mode: {status}[/dim]\n")
                continue

            self.state["messages"].append(HumanMessage(content=stripped))

            try:
                if self.verbose:
                    self.console.print()
                    self._invoke_verbose()
                else:
                    self._invoke_quiet()
            except KeyboardInterrupt:
                self.console.print("\n[dim]Interrupted. You can keep chatting.[/dim]\n")
            except Exception as e:
                self.console.print(f"\n[bold red]Error:[/bold red] {e}\n")
