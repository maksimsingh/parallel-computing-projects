DAG Execution Engine

Overview
A Python-based system for executing tasks defined as a Directed Acyclic Graph (DAG).
The engine supports parallel execution, dependency resolution, and resource-aware scheduling.

This project demonstrates how complex workflows can be executed efficiently using multithreading and task orchestration principles.

Features

DAG parsing from JSON input
Dependency-aware execution
Parallel task execution using custom thread pool
Resource management (CPU, RAM)
Planner-based scheduling system
Command-line interface for interaction

Architecture

The system is built around several core components:

Node – represents a task in the DAG
Planner – coordinates execution and resolves dependencies
RafThreadPool – executes tasks in parallel
Global resource manager – tracks CPU and RAM usage

Execution flow:

Load DAG from JSON
Resolve dependencies
Dispatch tasks when resources are available
Execute tasks in parallel
Update states and notify planners

Project Structure

dag-execution-engine/
│
├── dag_engine.py (main implementation)
├── data/
│ ├── build.json (example DAG)
│ ├── file1.txt
│ ├── file2.txt
│ ├── file3.txt

How to Run

Start the program:
python dag_engine.py

Then use commands:
load data/build.json
build targets
stats

Available Commands

load <path> – load DAG from JSON
build <target> – execute target node
stats – show execution statistics
describe <node> – inspect node details
cancel – stop scheduling new tasks
exit – safely terminate system

Concepts Demonstrated

Multithreading in Python
Synchronization (locks, condition variables)
Task scheduling and orchestration
Resource-constrained execution
Dependency graph processing (DAG)

Key Takeaway

This project showcases how to design and implement a simplified task execution engine similar to build systems (e.g., make/ninja), with support for parallel execution and resource management