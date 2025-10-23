graph TD
    83c7eaca{"Which body of water is by the author of ..."}
    style 83c7eaca fill:#cce5ff
    a29145b5["Who is the author of The Hollow Chest? ✓"]
    style a29145b5 fill:#ccffcc
    63abd21a["What is the birthplace of [the author of... ✗"]
    style 63abd21a fill:#ffcccc
    65c7e32b["Which body of water is by [the birthplac... ✗"]
    style 65c7e32b fill:#ffcccc
    83c7eaca --> a29145b5
    83c7eaca --> 63abd21a
    a29145b5 -.->|uses answer| 63abd21a
    83c7eaca --> 65c7e32b
    a29145b5 -.->|uses answer| 65c7e32b