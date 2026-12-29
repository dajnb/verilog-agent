"""Original, task-independent few-shot fragments. Each entry is (input, good, pitfall)."""

EXAMPLES = {
    "Inventory": (
        (
            "### Features\nWhen go is low, keep the previous sample.",
            'summary="go 为低时保持上次采样", evidence="When go is low, keep the previous sample."',
            "Splitting the condition from the effect or creating an ID for Features.",
        ),
        (
            "module parity(input [5:0] word, output odd); Internal wire t is used.",
            "One interface requirement for word[5:0] and odd. Preserve t as internal.",
            "Adding t to the external outputs.",
        ),
        (
            "Drop a packet if full. A full buffer discards the incoming packet.",
            "One conditional discard requirement with a verbatim quote.",
            "Counting the paraphrase as a second independent feature.",
        ),
    ),
    "Projection": (
        (
            "ID 12: clear takes priority over advance",
            '{"requirement":12,"category":"behavior","name":"clear_priority","value":"clear > advance","evidence":"clear takes priority over advance"}',
            "Using a fresh ID or classifying priority as a parameter.",
        ),
        (
            "ID 7: input [11:0] pixel",
            'requirement=7, category=ports, name=pixel_width, value=12, evidence="input [11:0] pixel"',
            "Reporting the upper index 11 as the width.",
        ),
    ),
    "Review": (
        (
            "The module header lists req and ack. A private pending bit tracks requests.",
            'If the interface is already represented, return {"findings":[]}.',
            "Inventing output pending or decomposing an already correct port list again.",
        ),
        (
            "A generic block description says decoder. The contract says register the decoded value.",
            "Honor the specified registered timing. No conflict.",
            "Assuming the name decoder forces combinational outputs.",
        ),
        (
            "Spec says active-low clear. IR says active_high.",
            'replace the existing polarity field with active_low, evidence="active-low clear".',
            "Adding a second polarity field or quoting a translation.",
        ),
    ),
    "SemanticIR": (
        (
            "input wire [9:0] sample, interpreted as signed",
            'width=10, port signedness={"status":"unknown","value":null,"evidence":null}, arithmetic=signed',
            "Changing the declared port type to signed.",
        ),
        (
            "input wire [N-1:0] pixels, parameter N=12",
            'Default width=12 with evidence="N=12". Preserve symbolic N in the RTL.',
            "Treating every symbolic range as a scalar.",
        ),
        (
            "Clear is sampled on the falling edge of tick, asserted at zero.",
            "clock=tick, edge=negedge, reset_type=synchronous, active_level=low",
            "Equating low polarity with asynchronous timing.",
        ),
    ),
    "Corrections": (
        (
            "Non-ANSI port tick in 'The rising edge of tick advances the phase.'",
            '{"path":"/ports/0/width","replacement":{"value":1,"status":"explicit","evidence":"rising edge of tick"}}',
            "Returning 'scalar declaration implies width 1' as evidence. This is not in the task.",
        ),
        (
            "Flagged /ports/1/width, original declaration output [4:0] addr",
            '{"path":"/ports/1/width","replacement":{"value":5,"status":"explicit","evidence":"[4:0]"}}',
            "Rewriting every port or quoting an inferred description.",
        ),
    ),
    "RouteReview": (
        (
            "One clocked stage, no queue or RAM. Initial memory=true.",
            '{"feature":"memory","present":false,"evidence":"no queue or RAM"}',
            "Matching a negated keyword.",
        ),
    ),
    "DesignPlan": (
        (
            "A controller must leave idle. An ambiguous formula produces next=active & request with active reset to 0.",
            "Trace both request values at idle. Flag the conflict with required progress for clarification.",
            "Assuming a state transition exists simply because a state register is present.",
        ),
        (
            "One module named edge_capture with a delayed sample and pulse",
            "One block edge_capture, dependencies=[], delayed sample is an internal register.",
            "Creating a separate module for each register.",
        ),
    ),
    "Generated": (
        (
            "Two registered stages capturing the preceding stage on each rising edge",
            "always @(posedge clk) begin stage_a <= din; stage_b <= stage_a; end",
            "Using blocking assignments that collapse the latency.",
        ),
        (
            "Subtract two signed 6-bit samples into a 7-bit result",
            "assign diff = $signed({a[5],a}) - $signed({b[5],b});",
            "Computing a narrow temporary first and widening after overflow.",
        ),
        (
            "A synchronous clear affects state, not the registered observation",
            "always @(posedge clk) begin state <= clear ? 0 : next; obs <= state; end",
            "Resetting obs merely because state has a reset.",
        ),
    ),
    "CodeReview": (
        (
            "An index resets to 0 and advances on each transfer. Compare old index with 4.",
            "The comparison hits on transfer 5, since the pre-edge sequence is 0,1,2,3,4.",
            "Reporting an off-by-one defect by testing the updated index.",
        ),
        (
            "always @(posedge clk) if (take) saved <= value;",
            "The register holds when take=0. No latch error.",
            "Demanding an explicit else assignment.",
        ),
    ),
    "Alignment": (
        (
            "Task: accumulate on enable. Imported id 7: saturate on overflow.",
            '{"id":7,"status":"unsupported","lines":[],"reason":"No saturation policy specified."}',
            "Marking saturation missing and changing the accumulator.",
        ),
    ),
    "Suite": (
        (
            "IDs 3=port shape, 8=select left, 9=select right",
            'cases=[{"goal":"sel low","ids":[8]},{"goal":"sel high","ids":[9]}], review_only=[3]. Row.case is 1 or 2.',
            "Putting 8 or 9 in row.case or repeating 8 in review_only.",
        ),
        (
            "4-bit XOR, inputs in order [a,b], one output, first case, Python evaluates a ^ b",
            '{"case":1,"inputs":[9,3],"expected":[]}',
            "Swapping port order or including a clock as data.",
        ),
    ),
    "CycleSuite": (
        (
            "Completion when pre-edge index equals K-1, index starts at zero",
            "Use an initialization row then K advance rows. Check the last advance and the next cycle.",
            "Stopping at the first row where the updated index equals K-1.",
        ),
        (
            "Edge assignments a<=x and b<=a. Initial a=0,b=0. Inputs x=1 then x=0.",
            "After the two edges the observed b values are [[0],[1]].",
            "Reading new a while computing b at the same edge.",
        ),
    ),
    "IndependentReview": (
        (
            "Odd parity of a 13-bit word",
            "Use expression popcount(word, 13) & 1 for the output.",
            "Returning one predicted number per stimulus.",
        ),
        (
            "Step 4 belongs to case 2 and actually satisfies the hold preconditions",
            '{"case":2,"step":4}',
            "Citing a step from a different case just because it has the same output.",
        ),
    ),
    "Trace": (
        (
            "ID 7 requires odd parity. Line 2 is a comment, line 3 is assign odd = ^word;",
            '{"id":7,"lines":[3]}',
            "Citing a comment or using the requirement ID as a line number.",
        ),
    ),
    "Patch": (
        (
            "Diagnostic reports unintended truncation of carry in a 4-bit sum",
            '{"old":"assign z = {1\'b0, low};","new":"assign z = {1\'b0, a} + {1\'b0, b};"}',
            "Replacing the entire module or changing the test to match a failure.",
        ),
    ),
}
EXAMPLES["Recovery"] = (
    (
        "Same failure after patch. Allowed actions include retrieve.",
        '{"action":"retrieve","reason":"Boundary case still fails","focus":"counter wraparound"}',
        "Repeating the failed edit or weakening a test.",
    ),
)
EXAMPLES["Candidate"] = EXAMPLES["Generated"]
EXAMPLES["CycleAudit"] = (EXAMPLES["CycleSuite"][1], EXAMPLES["CodeReview"][0])

EXAMPLES["TaskSpec"] = EXAMPLES["SemanticIR"][1:]
EXAMPLES["Logic"] = EXAMPLES["IndependentReview"][:1]

EXAMPLES["PlanFix"] = ((
    "Only cases/0/segments/0/repeat is invalid; one cycle is needed",
    '{"edits":[{"path":"cases/0/segments/0/repeat","value_json":"1"}]}',
    "Changing the inputs, goals, or unrelated rules.",
),)
EXAMPLES["ReviewLogic"] = EXAMPLES["Logic"]
EXAMPLES["ReviewClock"] = EXAMPLES["CycleSuite"][1:]
