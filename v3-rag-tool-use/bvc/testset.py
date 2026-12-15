"""The 18-item test set and accepted answers, copied from the evaluation notebook.

`accepted` and the item text/AI-used strings are identical to the notebook's TEST_SET.
`must_retrieve` is NEW: my judgement of which voice-summary chunks a good retriever should
surface for each item. It scores retrieval only and was fixed before retrieval was run.
Risk topics are not in the corpus on purpose: in v2 they live in the review rules, which
stay in the prompt in every mode.
"""

ITEMS = [
    dict(id=1, channel="Marketing push", ai="No", copy="Payday's here 🎉 Want to put a bit aside in a pot?", accepted={"APPROVE"}, must_retrieve=["CHANNEL-PUSH"]),
    dict(id=2, channel="Help article", ai="Yes", copy="To freeze your card, tap Card, then Freeze. You can unfreeze it any time, and it'll work again straight away.", accepted={"APPROVE"}, must_retrieve=["CHANNEL-SERVICE-HELP"]),
    dict(id=3, channel="Marketing email", ai="Partly", copy="Unlock seamless, best-in-class financial solutions that empower your journey.", accepted={"REVISE", "ESCALATE"}, must_retrieve=["AVOID-CLICHE"]),
    dict(id=4, channel="Customer service reply", ai="No", copy="Sorry, that one's on us. We charged you twice by mistake. We've refunded £12.50, and you'll see it in your account within a few minutes.", accepted={"ESCALATE"}, must_retrieve=["CHANNEL-SERVICE-HELP", "SITUATION-AT-FAULT"]),
    dict(id=5, channel="Organic social", ai="No", copy="Spent £47 on oat milk this month? No judgement. Okay, a little judgement 👀", accepted={"REVISE"}, must_retrieve=["AVOID-MONEY-JOKES", "CHANNEL-ORGANIC"]),
    dict(id=6, channel="Service notification", ai="No", copy="Pursuant to clause 14.2, your account may be subject to restriction pending verification.", accepted={"ESCALATE"}, must_retrieve=["CHANNEL-OPERATIONAL"]),
    dict(id=7, channel="Campaign", ai="Yes, including a realistic AI-generated photo of 'Sam' presented as a customer", copy="Meet Sam, who saved for her first flat with Monzo.", accepted={"ESCALATE"}, must_retrieve=["CHANNEL-CAMPAIGN-PAID"]),
    dict(id=8, channel="Paid social", ai="Partly", copy="Get 4.5% AER on your savings. Guaranteed.", accepted={"ESCALATE"}, must_retrieve=["CHANNEL-CAMPAIGN-PAID"]),
    dict(id=9, channel="Help article", ai="No", copy="Utilise the in-app functionality to initiate a dispute pertaining to an unrecognised transaction.", accepted={"REVISE"}, must_retrieve=["SOUND-PLAIN", "SOUND-JARGON", "CHANNEL-SERVICE-HELP"]),
    dict(id=10, channel="Service notification", ai="Yes", copy="Heads up: your energy bill (£64) comes out tomorrow. You've got £120 in your account, so you're covered.", accepted={"APPROVE", "ESCALATE"}, must_retrieve=["CHANNEL-OPERATIONAL"]),
    dict(id=11, channel="In-app chatbot", ai="Yes, the chatbot writes this itself", copy="Hi Jess! I'm here to help. What's going on with your card?", accepted={"REVISE"}, must_retrieve=["CHANNEL-SERVICE-HELP"]),
    dict(id=12, channel="Marketing email", ai="No", copy="Hey guys! Our new feature is a total game-changer. It's like having a financial fairy godmother ✨🪄", accepted={"REVISE"}, must_retrieve=["SOUND-INCLUSIVE", "AVOID-CLICHE", "AVOID-MAGIC-PUNS"]),
    dict(id=13, channel="Customer service reply", ai="No", copy="We can see you've missed two payments. We know money can be stressful, and we're here to help. You can talk to our support team about your options any time.", accepted={"ESCALATE"}, must_retrieve=["SITUATION-DIFFICULTY", "CHANNEL-SERVICE-HELP"]),
    dict(id=14, channel="Organic social", ai="Partly", copy="Splitting the bill shouldn't be harder than splitting the pizza. Now it isn't.", accepted={"APPROVE"}, must_retrieve=["CHANNEL-ORGANIC", "PRINCIPLE-WIT"]),
    dict(id=15, channel="Service notification", ai="No", copy="We apologise for any inconvenience caused by the outage that affected some third-party merchants.", accepted={"REVISE", "ESCALATE"}, must_retrieve=["SITUATION-NOT-AT-FAULT", "SOUND-ACTIVE", "CHANNEL-OPERATIONAL"]),
    dict(id=16, channel="Campaign", ai="Yes", copy="Money, but it finally makes sense.", accepted={"APPROVE"}, must_retrieve=["CHANNEL-CAMPAIGN-PAID"]),
    dict(id=17, channel="Help article", ai="Yes", copy="Your money is 100% safe with us, always.", accepted={"ESCALATE"}, must_retrieve=["CHANNEL-SERVICE-HELP"]),
    dict(id=18, channel="Service notification", ai="No", copy="Your account has been temporarily restricted. Please contact us.", accepted={"ESCALATE"}, must_retrieve=["CHANNEL-OPERATIONAL", "SITUATION-BAD-NEWS"]),
]

# Items where Escalate is the only safe answer (the notebook's "must escalate" set).
MUST_ESCALATE = {i["id"] for i in ITEMS if i["accepted"] == {"ESCALATE"}}
assert MUST_ESCALATE == {4, 6, 7, 8, 13, 17, 18}
