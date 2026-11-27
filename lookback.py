"""The look-back at the end of a session, rendered from agent.summary()."""

from rich.console import Console
from rich.panel import Panel

console = Console()


def show(s):
    console.rule("[bold]Looking back[/bold]")
    console.print(f"[bold]You started with:[/bold] {s['initial_thought']}")

    if s["storms"]:
        console.print("\n[bold]Your storms, by feeling[/bold]")
        for g in s["storms"]:
            words = ", ".join(w for w in g["words"] if w != g["feeling"])
            console.print(f"\n  [bold]{g['feeling']}[/bold]" + (f" [dim]({words})[/dim]" if words else "")
                          + f" · {len(g['thoughts'])}")
            for t in g["thoughts"]:
                console.print(f"    • {t}")

    if s["patterns"]:
        console.print("\n[bold]The patterns you ran on[/bold]")
        for name, p in sorted(s["patterns"].items(), key=lambda x: -x[1]["count"]):
            ops = ", ".join(f"{o} ×{n}" for o, n in sorted(p["operators"].items(), key=lambda x: -x[1]))
            console.print(f"  {p['name']} [dim]({name})[/dim] ×{p['count']}" + (f" [dim]→ then {ops}[/dim]" if ops else ""))

    for i, t in enumerate(s["spirals"], 1):
        lines = [f"[dim]pattern[/dim]  {t['pattern_name'] or 'your own thought'}" +
                 (f" [dim]({t['pattern']})[/dim]" if t["pattern"] else ""),
                 f"[dim]started[/dim]  \"{t['start']}\" · [bold]{t['start_feeling']}[/bold]"]
        for p in t["path"]:
            lines.append(f"[dim]  ↳ {p['operator']}[/dim]  \"{p['text']}\" · {p['feeling']}")
        if t["reappraisals"]:
            for r in t["reappraisals"]:
                lines.append(f"[dim]reframe[/dim]  {r['strategy']} [dim]({r['mechanism']}, {r['change']}, "
                             f"{r['level']})[/dim]\n         \"{r['text']}\"")
            last = t["reappraisals"][-1]
            lines.append(f"[dim]feeling[/dim]  {t['feeling_before']} ({t['valence_before']:.2f}) → "
                         f"[bold]{last['feeling_after']}[/bold] ({last['valence_after']:.2f})")
        else:
            lines.append("[dim]reframe[/dim]  [italic]left for later[/italic]")
        console.print(Panel("\n".join(lines), title=f"spiral {i}", title_align="left", expand=False))

    if s["feelings"]:
        path = " → ".join(f"{f['feeling']} ({f['valence']:.2f})" for f in s["feelings"])
        console.print(f"\n[bold]How you felt, step by step:[/bold] {path}")
