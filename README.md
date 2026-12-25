# From Penetration Tester to AI/ML Engineer

I'm a penetration tester (**OSCP, CISSP**) moving into AI/ML engineering. I learn by building each piece from scratch, testing it, and logging every session here, mistakes included.

**Working toward:** an ML engineering role at Anthropic. I plan to start applying in July 2027.

**Working on now:** my own [autograd engine](builds/06-autograd). It calculates gradients automatically, and on Day 38 it trained its first neuron.

---

## The path

```mermaid
flowchart TB
    subgraph done["✅ Done"]
        direction LR
        A["Transformer<br/>in NumPy"] --> B["Neuron"] --> C["Layer"] --> D["Loss"] --> E["Gradient<br/>descent"] --> F["Chain<br/>rule"]
    end
    subgraph now["🔨 Now"]
        G["Autograd engine"]
    end
    subgraph next["Next"]
        direction LR
        H["Adam +<br/>ResNet"] --> I["Tokenizer +<br/>my own GPT"] --> J["Scaling-law<br/>study"] --> K["Evals +<br/>red teaming"] --> L["Apply"]
    end
    done --> now --> next
    classDef d fill:#0f766e,stroke:#0f766e,color:#ffffff
    classDef n fill:#f59e0b,stroke:#b45309,color:#111111
    classDef x fill:#e5e7eb,stroke:#9ca3af,color:#111111
    class A,B,C,D,E,F d
    class G n
    class H,I,J,K,L x
    style done fill:none,stroke:#0f766e
    style now fill:none,stroke:#f59e0b
    style next fill:none,stroke:#9ca3af
```

| When | What I'm building |
|---|---|
| **Now** | Autograd engine: study what each part of the training loop does, then train on more than one example |
| **Jan–Feb 2027** | Adam and ResNet, then a tokenizer and a small GPT trained with it |
| **Mar–Apr** | A small scaling-law study on my own models, with a write-up |
| **May–Jun** | A public evaluation and red-teaming toolkit, which is where my security background fits |
| **Jul** | Start applying |

---

## What I've built

| Build | What it does | How I checked it |
|---|---|---|
| [Transformer](code/papers/attention_is_all_you_need) | Encoder, decoder block and attention from *Attention Is All You Need*, in NumPy | Proved that attention ignores word order and that masking hides future words |
| [06 · Autograd engine](builds/06-autograd) | Finds every gradient in one backward pass, then trains a neuron. Supports `+`, `-`, `*` and powers | 15 tests, including a check against numerical gradients |
| [05 · Chain rule](builds/05-chain) | Backpropagation by hand for one neuron | Exactly 8.0, against 7.99999… measured |
| [04 · Gradient descent](builds/04-slope) | Numerical derivative and gradient descent | Converges at a learning rate of 0.1, diverges at 1.05 |
| [03 · Loss](builds/03-loss) | Softmax and cross-entropy | Matches the hand calculation |
| [02 · Layer](builds/02-layer) | A layer of neurons as a matrix multiply | Matches the hand calculation |
| [01 · Neuron](builds/01-neuron) | Dot product, bias and ReLU | Loop and NumPy versions agree |

I write the build code myself. Claude is my tutor: it quizzes me, reviews my code, and helps with tests and session logs.

---

## Certifications

| Certification | Status |
|---|---|
| OSCP (OffSec Certified Professional) | ✅ Earned |
| CISSP (Certified Information Systems Security Professional) | ✅ Earned |
| AWS Certified Machine Learning Engineer – Associate | 🔨 Studying |

---

## Latest sessions

- **Day 39:** added subtraction and the power rule to my autograd engine. [Log](days/day_39.md)
- **Day 38:** my autograd engine trained its first neuron, taking the loss from 9 to 0.16. [Log](days/day_38.md)
- **Day 37:** short day, with cards on logs, reused nodes and activations. [Log](days/day_37.md)
- **Day 36:** found and fixed a bug that doubled gradients when a node was reused. [Log](days/day_36.md)
- **Day 35:** one call now fills in every gradient. [Log](days/day_35.md)

**[All sessions](days/README.md)** · **[Hours log](HOURS.md)** · **[LeetCode log](drills/leetcode/README.md)** · **[Why I started](INTRO.md)**

---

## Reading

**Papers read:** Attention Is All You Need (built) · GPT-3 · DataPerf · AdderNet · Small Language Models are the Future of Agentic AI

**Books:** *AI Engineering* (finished). Next are *Build a Large Language Model From Scratch* for the GPT build and *Designing Data-Intensive Applications* for system design.
