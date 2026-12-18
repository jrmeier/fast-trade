# Contributing

When contributing to this repository, please first discuss the change you wish to make via issue, email, discord (send me an email first) or a comment on the pull request. I'm open to any and all feedback/suggestions for this library and I believe code is the best way to prove your point. What I'm saying is if you have a good idea and want to see it in fast-trade, build it! I understand this library isn't perfect the code can be hard to follow, but I'm doing my best! If you see an optimization or something you think would be a bit more clear, please open a pull request with the fix and I'm happy to add it!

Please note we have a code of conduct, please follow it in all your interactions with the project.

## Local Development

From the repo root:

```bash
python -m venv venv
source venv/bin/activate
pip install -e ".[dev]"
```

Run the usual checks before opening a PR:

```bash
python -m pytest
flake8
coverage run -m pytest && coverage report -m
```

For research changes, run the [offline example](SWING_RESEARCH.md#try-the-workflow-offline) against synthetic candles. Keep generated files in the [user archive](../README.md#local-storage). Commit reusable code, deterministic tests, YAML hypotheses and reviewed findings. State the data period, costs, search budget and prior use of evaluation data when reporting results.

See the [release checklist](RELEASE.md) and [repository conventions](../AGENTS.md).

## Pull Request Process

1. New code should be:
   * backwards compatible when practical (document breaking changes; see `docs/CHANGELOG.md`)
   * fast*
   * unit tested
   * well documented
   * clean (only useful comments, no commented out branches of code using typehints, etc)
   * Polars-native for dataframe APIs (do not reintroduce pandas)

2. Once all of the above is done, please create a pull request

3. I'll review the pull request and if it's good, I'll merge it and do a release.

## Code of Conduct

### Our Pledge

In the interest of fostering an open and welcoming environment, we as
contributors and maintainers pledge to making participation in our project and
our community a harassment-free experience for everyone, regardless of age, body
size, disability, ethnicity, gender identity and expression, level of experience,
nationality, personal appearance, race, religion, or sexual identity and
orientation.

### Our Standards

Examples of behavior that contributes to creating a positive environment
include:

* Using welcoming and inclusive language
* Being respectful of differing viewpoints and experiences
* Gracefully accepting constructive criticism
* Focusing on what is best for the community
* Showing empathy towards other community members

Examples of unacceptable behavior by participants include:

* The use of sexualized language or imagery and unwelcome sexual attention or
advances
* Trolling, insulting/derogatory comments, and personal or political attacks
* Public or private harassment
* Publishing others' private information, such as a physical or electronic
  address, without explicit permission
* Other conduct which could reasonably be considered inappropriate in a
  professional setting

### Our Responsibilities

Project maintainers are responsible for clarifying the standards of acceptable
behavior and are expected to take appropriate and fair corrective action in
response to any instances of unacceptable behavior.

Project maintainers have the right and responsibility to remove, edit, or
reject comments, commits, code, wiki edits, issues, and other contributions
that are not aligned to this Code of Conduct, or to ban temporarily or
permanently any contributor for other behaviors that they deem inappropriate,
threatening, offensive, or harmful.

### Scope

This Code of Conduct applies both within project spaces and in public spaces
when an individual is representing the project or its community. Examples of
representing a project or community include using an official project e-mail
address, posting via an official social media account, or acting as an appointed
representative at an online or offline event. Representation of a project may be
further defined and clarified by project maintainers.

### Enforcement

Instances of abusive, harassing, or otherwise unacceptable behavior may be
reported by contacting the project team at fast_trade@jedm.dev. All
complaints will be reviewed and investigated and will result in a response that
is deemed necessary and appropriate to the circumstances. The project team is
obligated to maintain confidentiality with regard to the reporter of an incident.
Further details of specific enforcement policies may be posted separately.

Project maintainers who do not follow or enforce the Code of Conduct in good
faith may face temporary or permanent repercussions as determined by other
members of the project's leadership.

### Attribution

This Code of Conduct is adapted from the [Contributor Covenant][homepage], version 1.4,
available at [http://contributor-covenant.org/version/1/4][version]

[homepage]: http://contributor-covenant.org
[version]: http://contributor-covenant.org/version/1/4/
