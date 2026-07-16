wf = Workflow()

# Define Variables
chunk = wf.add_variable("chunk", "InputVar")
prev_summary = wf.add_variable("prev_summary", "IntermediateVar")
summary = wf.add_variable("summary", "OutputVar")

FIRST_PROMPT = (
    "Write an one-sentence summary (AS SHORT AS POSSIBLE) of the following: "
    "{chunk} CONCISE SUMMARY:"
)

REFINE_PROMPT = (
    "Your job is to produce an one-sentence summary (AS SHORT AS POSSIBLE) for a long document.\n"
    "We have the opportunity to refine the existing summary"
    "(only if needed) with some more context below.\n"
    "------------\n{chunk}\n------------\n"
    "We have provided an existing summary up to a certain point, refine the original summary in English using this summary:\n------------\n"
    "{prev_summary}"
)

wf.add_task(prompt=FIRST_PROMPT, task_output="prev_summary")
wf.add_task(prompt=REFINE_PROMPT, task_output="summary")

# set_segment_repeat:
#   prefix_count      - count of one-shot prefix tasks; task i uses segments[i]
#   repeat_task_index - task index repeated for segments[prefix_count:]
#   repeat_inputs     - map prompt variable -> prior task output variable,
#                       applied before each repeat step; if the source output
#                       is not available yet, the prompt variable binding
#                       from earlier tasks is kept
wf.set_segment_repeat(
    prefix_count=1,
    repeat_task_index=1,
    repeat_inputs={"prev_summary": "summary"},
)
