import threading
from queue import Queue, Empty
import json
import os

resource = {
    "total": {"CPU": 0, "RAM": 0.0},
    "used": {"CPU": 0, "RAM": 0.0},
}
resource_cond = threading.Condition()
action_types = ("shell", "py")
file2_lock = threading.Lock()
file3_lock = threading.Lock()
file1_lock = threading.Lock()
targets = []
graph = None
main_q = Queue()
is_graph = False
active_planners = 0
active_planners_lock = threading.Lock()
planner_count_cond = threading.Condition(active_planners_lock)
cancel_requested = False
cancel_lock = threading.Lock()

class Node:
    def __init__(self, id, deps, action, resources, inputs=None, outputs=None):
        self.id = id
        self.deps = list(deps or [])
        self.action = action
        self.resources = dict(resources or {})
        self.inputs = list(inputs or [])
        self.outputs = list(outputs or [])
        self.state = "PENDING"
        self.remain = len(self.deps)
        self.last_error = None
        self.cond = threading.Condition()
        self.planner_started = False

def ensure_dir(path: str):
    dirpath = os.path.dirname(path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

def task_file1(node_name: str):
    path = "data/file1.txt"
    ensure_dir(path)
    with file1_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"file 1 [{node_name}]\n")

def task_file2(node_name: str):
    path = "data/file2.txt"
    ensure_dir(path)
    with file2_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"file 2 [{node_name}]\n")

def task_file3(node_name: str):
    path ="data/file3.txt"
    ensure_dir(path)
    with file3_lock:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"file 3 [{node_name}]\n")

class RafThreadPool:
    def __init__(self, num_threads: int):
        self.num_threads = num_threads
        self.tasks_q = Queue()
        self.state = "OPEN"
        self.send_break = False
        self.busy = 0
        self.lock = threading.Lock()
        self.threads = []
        for i in range(self.num_threads):
            t = threading.Thread(
                target=self.worker,
                name=f"Worker[{i}]",
            )
            t.start()
            self.threads.append(t)

    def worker(self):
        while True:
            item = self.tasks_q.get()
            if item is None:
                self.tasks_q.task_done()
                break
            action, node_name = item
            node = None

            with self.lock:
                self.busy += 1

            try:
                node = graph.get(node_name)
                if action == "file1":
                    task_file1(node_name)
                elif action == "file2":
                    task_file2(node_name)
                elif action == "file3":
                    task_file3(node_name)
                else:
                    raise RuntimeError(f"unknown action '{action}'")

                with node.cond:
                    node.last_error = ""
                    node.state = "DONE"
                    node.cond.notify_all()

            except Exception as e:
                if node is not None:
                    err = f"worker error while executing action='{action}'"
                    with node.cond:
                        node.last_error = err
                        node.state = "FAILED"
                        node.cond.notify_all()
            finally:
                if node is not None:
                    cpu = int(node.resources.get("CPU", 0))
                    ram = float(node.resources.get("RAM", 0.0))
                    with resource_cond:
                        resource["used"]["CPU"] -= cpu
                        resource["used"]["RAM"] -= ram
                        resource_cond.notify_all()
                with self.lock:
                    self.busy -= 1
                self.tasks_q.task_done()

    def apply_async(self, action: str, node_name: str):
        with self.lock:
            if self.state != "OPEN":
                return False
            self.tasks_q.put((action, node_name))
            return True

    def close(self):
        with self.lock:
            if self.state == "CLOSED":
                return
            if self.state != "CLOSING":
                self.state = "CLOSING"
            if not self.send_break:
                self.send_break = True
                for i in range(self.num_threads):
                    self.tasks_q.put(None)
        self.tasks_q.join()
        self.join()
        with self.lock:
            self.state = "CLOSED"

    def is_closed(self):
        with self.lock:
            return self.state

    def join(self):
        for t in self.threads:
            t.join()

    def terminate(self):
        with self.lock:
            self.state = "CLOSED"

        while True:
            try:
                item = self.tasks_q.get_nowait()
            except Empty:
                break
            if item is None:
                self.tasks_q.task_done()#smanjimo count
                continue
            try:
                action, node_name = item
                node = graph.get(node_name)
                if node is not None:
                    with node.cond:
                        node.last_error = "terminated before execution"
                        node.state = "FAILED"
                        node.cond.notify_all()
                        cpu = int(node.resources.get("CPU", 0))
                        ram = float(node.resources.get("RAM", 0.0))
                    with resource_cond:
                        resource["used"]["CPU"] -= cpu
                        resource["used"]["RAM"] -= ram
                        resource_cond.notify_all()
            finally:
                self.tasks_q.task_done()
        with self.lock:
            if not self.send_break:
                self.send_break = True
                for i in range(self.num_threads):
                    self.tasks_q.put(None)

        self.tasks_q.join()
        self.join()

    def num_active(self):
        with self.lock:
            return self.busy

raf_thread_pool = RafThreadPool(4)

def start_planner_if_needed(nid: str, parent_name: str):
    with cancel_lock:
        if cancel_requested:
            return
    if raf_thread_pool.is_closed() != "OPEN":
         return
    node = graph.get(nid)
    if node is None:
        return
    should_start = False
    with node.cond:
        if node.state in ("DONE", "FAILED", "RUNNING"):
            return
        if not node.planner_started:
            node.planner_started = True
            should_start = True
            pname = f"{nid}<-{parent_name}"
    if should_start:
        th = threading.Thread(
            target=planner,
            args=(nid, pname),
            name=f"Planner[{nid}]",
            daemon=True,
        )
        th.start()

def node_is_ready(nid: str, name: str):
    node = graph.get(nid)
    if node is None:
        return False
    with node.cond:
        deps = tuple(node.deps or ())

    for d in deps:
        dep = graph.get(d)
        if dep is None:
            return False
        with dep.cond:
            st = dep.state
            started = dep.planner_started
        if st == "FAILED":
            return False
        if st != "DONE":
            if st != "RUNNING" and not started:
                start_planner_if_needed(d, name)
            with dep.cond:
                while dep.state not in ("DONE", "FAILED"):
                    with cancel_lock:
                        if cancel_requested:
                            return False
                    if raf_thread_pool.is_closed() != "OPEN":
                        return False
                    dep.cond.wait()
                if dep.state == "FAILED":
                    return False
    return True

def planner(target: str, name: str) :
    global active_planners
    with cancel_lock:
        if cancel_requested:
            main_q.put(f"[planner {name}] exit: cancel requested")
            return
    with active_planners_lock:
        active_planners += 1
        planner_count_cond.notify_all()
    try:
        main_q.put(f"[planner {name}] start target={target}")

        if not isinstance(graph, dict) or target not in graph:
            main_q.put(f"[planner {name}] error: unknown target '{target}'")
            return

        node = graph[target]
        with node.cond:
            if not node.planner_started:
                node.planner_started = True

        if not node_is_ready(target, name):
            main_q.put(f"[planner {name}] exit: deps of {target} FAILED or not resolvable")
            return

        with node.cond:
            if node.state in ("DONE", "FAILED", "RUNNING"):
                main_q.put(f"[planner {name}] exit: {target} already {node.state}")
                return
            cpu = int(node.resources.get("CPU", 0))
            ram = float(node.resources.get("RAM", 0.0))

        with resource_cond:
            used, total = resource["used"], resource["total"]
            while used["CPU"] + cpu > total["CPU"] or used["RAM"] + ram > total["RAM"]:
                resource_cond.wait()
            used["CPU"] += cpu
            used["RAM"] += ram

        with node.cond:
            if node.state in ("DONE", "FAILED", "RUNNING"):
                with resource_cond:
                    resource["used"]["CPU"] -= cpu
                    resource["used"]["RAM"] -= ram
                    resource_cond.notify_all()
                main_q.put(f"[planner {name}] exit: {target} unexpected state={node.state}")
                return

            if node.state == "PENDING":
                node.state = "READY"
            if node.state != "READY":
                with resource_cond:
                    resource["used"]["CPU"] -= cpu
                    resource["used"]["RAM"] -= ram
                    resource_cond.notify_all()
                main_q.put(f"[planner {name}] exit: {target} state={node.state}, not dispatching")
                return

            node.state = "RUNNING"
        if raf_thread_pool.is_closed() != "OPEN" :
            with node.cond:
                node.last_error = "pool closed before dispatch"
                node.state = "FAILED"
                node.cond.notify_all()
            with resource_cond:
                resource["used"]["CPU"] -= cpu
                resource["used"]["RAM"] -= ram
                resource_cond.notify_all()
            main_q.put(f"[planner {name}] exit: pool closed, not dispatching {target}")
            return
        with node.cond:
            n = node.action
            a = node.id
        good = raf_thread_pool.apply_async(n, a)
        if not good:
            with node.cond:
                node.last_error = "failed to submit task to pool"
                node.state = "FAILED"
                node.cond.notify_all()
            with resource_cond:
                resource["used"]["CPU"] -= cpu
                resource["used"]["RAM"] -= ram
                resource_cond.notify_all()
            main_q.put(f"[planner {name}] exit: failed to submit {target} (pool rejected)")
            return
        with node.cond:
            while node.state not in ("DONE", "FAILED"):
                node.cond.wait()
        main_q.put(f"[planner {name}] {target} finished")
    except Exception as e:
        main_q.put(f"[planner {name}] error: {e}")
    finally:
        main_q.put(f"[planner {name}] stop")
        with active_planners_lock:
            active_planners -= 1
            planner_count_cond.notify_all()

def command_build(args):
    try:
        main_q.put("[build] started")
        if not isinstance(graph, dict) or not graph:
            main_q.put("[build] error: graph is empty; run: load <path.json>")
            return
        if not args:
            main_q.put("[build] error: no targets provided")
            return
        if not all(isinstance(x, str) for x in args):
            main_q.put("[build] error: bad targets input")
            return

        if len(args) == 1 and args[0] == "targets":
            targ = targets
        else:
            targ = args

        missing = [t for t in targ if t not in graph]
        if missing:
            main_q.put(f"[build] error: unknown targets: {', '.join(missing)}")
            return

        main_q.put(f"[build] targets: {', '.join(targ)}")

        planner_threads = []
        for i, node_name in enumerate(targ, start=1):
            node = graph[node_name]
            start_thread = False
            with node.cond:
                if node.state in ("DONE", "FAILED", "RUNNING"):
                    main_q.put(f"[build] skip {node_name}: state={node.state}")
                elif node.planner_started:
                    main_q.put(f"[build] skip {node_name}: planner already started")
                else:
                    node.planner_started = True
                    start_thread = True

            if not start_thread:
                continue
            name = f"{node_name}#{i}"
            th = threading.Thread(
                target=planner,
                args=(node_name, name),
                name=f"Planner[{name}]",
            )
            planner_threads.append(th)
            th.start()

        for th in planner_threads:
            th.join()
    except Exception as e:
        main_q.put(f"[build] error: {e}")
    finally:
        main_q.put("[build] finished")
        main_q.put(None)

def norm_cpu(v):
    if isinstance(v, bool) or not isinstance(v, int):
        raise ValueError(f"CPU must be an int")
    if v < 0:
        raise ValueError(f"CPU must be a non-negative integer")
    return int(v)

def norm_ram(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"RAM must be a float")
    if v < 0.0:
        raise ValueError(f"RAM must be a non-negative number")
    return float(v)

def command_load(args):
    global graph, resource, targets, is_graph
    try:
        main_q.put("[load] started")
        if not args:
            main_q.put("[load] error: no args for load")
            return

        if is_graph:
            main_q.put("[load] error: graph already loaded; restart or run clean to reload")
            return
        path = args[0]
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except FileNotFoundError:
            main_q.put(f"[load] error: file not found: {path}")
            return
        except json.JSONDecodeError as e:
            main_q.put(f"[load] error: invalid JSON at {path}: {e}")
            return
        if not isinstance(data, dict): # ako root nije dict
            main_q.put("[load] error: root JSON must be an object")
            return

        capacity = data.get("capacity")
        nodes = data.get("nodes")
        t = data.get("targets", []) or []

        if not isinstance(capacity, dict):
            main_q.put("[load] error: 'capacity' must be a dictionary of values")
            return
        if not isinstance(nodes, list):
            main_q.put("[load] error: 'nodes' must be an array")
            return
        if not isinstance(t, list):
            main_q.put("[load] error: 'targets' must be an array if provided")
            return

        try:
            graph_cpu = norm_cpu(capacity.get("CPU", capacity.get("cpu")))
            graph_ram = norm_ram(capacity.get("RAM", capacity.get("ram")))
        except Exception as e:
            main_q.put(f"[load] error: {e}")
            return

        used_ids = set()
        new_graph = {}

        for idx, n in enumerate(nodes):
            if not isinstance(n, dict):
                main_q.put(f"[load] error: nodes[{idx}] must be an object")
                return

            nid = n.get("id")
            if not isinstance(nid, str) or not nid:
                main_q.put(f"[load] error: nodes[{idx}].id must be non-empty string")
                return
            if nid in used_ids:
                main_q.put(f"[load] error: duplicate node id: {nid}")
                return
            used_ids.add(nid)

            deps_raw = n.get("deps", None)
            if deps_raw is None:
                deps = []
            elif not isinstance(deps_raw, list):
                main_q.put(f"[load] error: node[{nid}].deps must be a list (or None)")
                return
            elif not all(isinstance(d, str) for d in deps_raw):
                main_q.put(f"[load] error: node[{nid}].deps must be a list of strings")
                return
            else:
                deps = deps_raw

            action_raw = n.get("action", None)
            if action_raw is None:
                action = None
            elif not isinstance(action_raw, dict):
                main_q.put(f"[load] error: node[{nid}].action must be a dict or null")
                return
            else:
                keys = set(action_raw.keys())
                if keys != {"type", "cmd"}:
                    main_q.put(f"[load] error: node[{nid}].action must contain exactly 'type' and 'cmd'")
                    return
                at = action_raw.get("type")
                cmd = action_raw.get("cmd")
                if not isinstance(at, str) or at != ".py":
                    main_q.put(f"[load] error: node[{nid}].action.type must be '.py'")
                    return
                if not isinstance(cmd, str) or not cmd.strip():
                    main_q.put(f"[load] error: node[{nid}].action.cmd must be a non-empty string")
                    return
                action = action_raw.get("cmd")

            inputs_raw = n.get("inputs", None)
            if inputs_raw is None:
                inputs = []
            elif not isinstance(inputs_raw, list):
                main_q.put(f"[load] error: node[{nid}].inputs must be a list (or None)")
                return
            elif not all(isinstance(s, str) for s in inputs_raw):
                main_q.put(f"[load] error: node[{nid}].inputs must be a list of strings")
                return
            else:
                inputs = inputs_raw

            outputs_raw = n.get("outputs", None)
            if outputs_raw is None:
                outputs = []
            elif not isinstance(outputs_raw, list):
                main_q.put(f"[load] error: node[{nid}].outputs must be a list (or None)")
                return
            elif not all(isinstance(s, str) for s in outputs_raw):
                main_q.put(f"[load] error: node[{nid}].outputs must be a list of strings")
                return
            else:
                outputs = outputs_raw

            resources_raw = n.get("resources", None)
            node_cpu = 0
            node_ram = 0.0
            if resources_raw is None:
                pass
            elif not isinstance(resources_raw, dict):
                main_q.put(f"[load] error: node[{nid}].resources must be an object (or null)")
                return
            else:
                if len(resources_raw) > 2:
                    main_q.put(f"[load] error: node[{nid}].resources must contain only CPU and/or RAM")
                    return
                allowed = ("cpu", "ram")
                seen_cpu = False
                seen_ram = False
                for key, val in resources_raw.items():
                    if not isinstance(key, str) or not key:
                        main_q.put(f"[load] error: node[{nid}].resources keys must be non-empty strings")
                        return
                    k = key.lower()
                    if k not in allowed:
                        main_q.put(
                            f"[load] error: node[{nid}].resources contains unknown key '{k}'; allowed only CPU/RAM")
                        return
                    if k == "cpu":
                        if seen_cpu:
                            main_q.put(f"[load] error: node[{nid}].resources has duplicate key for CPU")
                            return
                        seen_cpu = True
                        if val is None:
                            node_cpu = 0
                        else:
                            try:
                                node_cpu = norm_cpu(val)
                            except Exception as e:
                                main_q.put(f"[load] error: {e}")
                                return
                    elif k == "ram":
                        if seen_ram:
                            main_q.put(f"[load] error: node[{nid}].resources has duplicate key for RAM")
                            return
                        seen_ram = True
                        if val is None:
                            node_ram = 0.0
                        else:
                            try:
                                node_ram = norm_ram(val)
                            except Exception as e:
                                main_q.put(f"[load] error: {e}")
                                return

            if node_cpu > graph_cpu or node_ram > graph_ram:
                main_q.put(
                    f"[load] error: node '{nid}' requests CPU={node_cpu}, RAM={node_ram} exceeds capacity CPU={graph_cpu}, RAM={graph_ram}"
                )
                return

            new_graph[nid] = Node(
                id=nid,
                deps=deps,
                action=action,
                resources={"CPU": node_cpu, "RAM": node_ram},
                inputs=inputs,
                outputs=outputs,
            )
            main_q.put(f"loaded {nid}")

        for nid, node in new_graph.items():
            for d in node.deps:
                if d not in new_graph:
                    main_q.put(f"[load] error: node[{nid}] has unknown dependency '{d}'")
                    return
                if d == nid:
                    main_q.put(f"[load] error: node[{nid}] cannot depend on itself")
                    return

        if t:
            missing_targets = [x for x in t if x not in new_graph]
            if missing_targets:
                main_q.put(f"[load] error: unknown targets: {', '.join(missing_targets)}")
                return

        graph = new_graph
        targets = list(t)
        resource["total"] = {"CPU": graph_cpu, "RAM": graph_ram}
        resource["used"] = {"CPU": 0, "RAM": 0.0}
        is_graph = True

        main_q.put(f"[load] ok: nodes={len(graph)}, CPU={graph_cpu}, RAM={graph_ram}")
        if targets:
            main_q.put(f"[load] targets: {', '.join(targets)}")

    except Exception as e:
        main_q.put(f"[load] error: {e}")
    finally:
        main_q.put("[load] finished")
        main_q.put(None)

def command_clean(args):
    try:
        main_q.put("[clean] started")

    except Exception as e:
        main_q.put(f"[clean] error: {e}")
    finally:
        main_q.put("[clean] finished")
        main_q.put(None)

def command_stats(args):
    try:
        main_q.put("[stats] started")
        main_q.put("[stats] collecting...")

        total_nodes = len(graph) if isinstance(graph, dict) else 0

        state_counts = {"PENDING": 0, "READY": 0, "RUNNING": 0, "DONE": 0, "FAILED": 0}
        for node in graph.values():
            with node.cond:
                st = node.state
            if st in state_counts:
                state_counts[st] += 1

        with resource_cond:
            used_cpu = resource["used"]["CPU"]
            used_ram = resource["used"]["RAM"]
            total_cpu = resource["total"]["CPU"]
            total_ram = resource["total"]["RAM"]

        active_workers = raf_thread_pool.num_active()

        with active_planners_lock:
            planners_running = active_planners

        main_q.put(f"[stats] nodes: {total_nodes}")
        main_q.put(
            "[stats] states: "
            f"PENDING={state_counts['PENDING']} "
            f"READY={state_counts['READY']} "
            f"RUNNING={state_counts['RUNNING']} "
            f"DONE={state_counts['DONE']} "
            f"FAILED={state_counts['FAILED']}"
        )
        main_q.put(
            f"[stats] resources: CPU used={used_cpu}/{total_cpu} "
            f"RAM used={used_ram}/{total_ram}"
        )
        main_q.put(f"[stats] num_active: {active_workers}")
        main_q.put(f"[stats] planners: {planners_running}")

    except Exception as e:
        main_q.put(f"[stats] error: {e}")
    finally:
        main_q.put("[stats] finished")
        main_q.put(None)

def command_describe(args):
    try:
        main_q.put("[describe] started")
        if not args:
            main_q.put("Usage: describe <node id>")
            return
        if len(args) > 1:
            main_q.put(f"[describe] error: too many arguments: expected 1, got {len(args)}")
            return

        node_id = args[0]
        node = graph.get(node_id) if isinstance(graph, dict) else None
        if node is None:
            main_q.put(f"[describe] error: Unknown node: {node_id}")
            return

        with node.cond:
            copy_node = {
                "id": node.id,
                "state": node.state,
                "remain": node.remain,
                "deps": list(node.deps),
                "resources": dict(node.resources),
                "inputs": list(node.inputs),
                "outputs": list(node.outputs),
                "last_error": node.last_error,
            }

        main_q.put(f"[describe] id={copy_node['id']}")
        main_q.put(f"[describe] state={copy_node['state']} remain={copy_node['remain']}")
        main_q.put(f"[describe] deps={copy_node['deps']}")
        main_q.put(
            f"[describe] resources CPU={copy_node['resources'].get('CPU', 0)} RAM={copy_node['resources'].get('RAM', 0.0)}")
        main_q.put(f"[describe] inputs={copy_node['inputs']}")
        main_q.put(f"[describe] outputs={copy_node['outputs']}")
        if copy_node["last_error"]:
            main_q.put(f"[describe] last_error={copy_node['last_error']}")

    except Exception as e:
        main_q.put(f"[describe] error: {e}")
    finally:
        main_q.put("[describe] finished")
        main_q.put(None)

def is_build_in_progress():
    with active_planners_lock:
        if active_planners > 0:
            return True
    if raf_thread_pool.num_active() > 0:
        return True
    return False

def command_cancel(args):
    global raf_thread_pool, cancel_requested
    try:
        main_q.put("[cancel] started")
        if not is_build_in_progress():
            main_q.put("[cancel] no build in progress")
            return

        with cancel_lock:
            cancel_requested = True

        n = raf_thread_pool.num_threads
        raf_thread_pool.terminate()

        with resource_cond:
            resource_cond.notify_all()

        for node in graph.values():
            with node.cond:
                node.cond.notify_all()

        with active_planners_lock:
            while active_planners > 0:
                planner_count_cond.wait()

        raf_thread_pool = RafThreadPool(n)
        with cancel_lock:
            cancel_requested = False

        main_q.put("[cancel] done")
    except Exception as e:
        main_q.put(f"[cancel] error: {e}")
    finally:
        main_q.put("[cancel] finished")
        main_q.put(None)


def main():
    print("Enter your command:")
    commands = ("load","build","clean","stats","describe","cancel")
    global raf_thread_pool, cancel_requested
    while True:
        try:
            line = input(">").strip()
        except EOFError:
            break

        if not line:
            continue

        parts = line.split()
        cmd, args = parts[0], parts[1:]

        if cmd == "exit":
            try:
                if is_graph and is_build_in_progress():
                    # запрос отмены
                    with cancel_lock:
                        cancel_requested = True

                    raf_thread_pool.terminate()
                    with resource_cond:
                        resource_cond.notify_all()

                    for node in graph.values():
                        with node.cond:
                            node.cond.notify_all()

                    with active_planners_lock:
                        while active_planners > 0:
                            planner_count_cond.wait()

                raf_thread_pool.close()
            finally:
                print("Bye Bye")
                break
        if cmd not in commands:
            print(f"Unknown command: {cmd}")
            continue
        if not is_graph and cmd != "load":
            print("Graph not loaded. Run: load <path.json> first.")
            continue
        if is_graph and cmd == "load":
            print("Graph already loaded. Restart or run clean to reload.")
            continue

        if cmd == "load":
            t = threading.Thread(target=command_load, args=(args,))
        elif cmd == "build":
            t = threading.Thread(target=command_build, args=(args,),)
        elif cmd == "clean":
            t = threading.Thread(target=command_clean, args=(args,))
        elif cmd == "stats":
            t = threading.Thread(target=command_stats, args=(args,))
        elif cmd == "describe":
            t = threading.Thread(target=command_describe, args=(args,))
        elif cmd == "cancel":
            t = threading.Thread(target=command_cancel, args=(args,))

        t.start()
        while True:
            message = main_q.get()
            if message is None:
                break
            print(message)


if __name__ == "__main__":
    main()
    '''
    Comands
    load data\build.json
    build targets
    stats
    describe j
    cancel
    exit
    '''