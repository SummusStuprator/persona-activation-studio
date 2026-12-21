# Data and permissions

You may write in your own words, use synthetic data you've created, or use data for which you have the right to collect, train on and distribute as intended. If a persona is derived from a real person, label it as such and understand that what they say is not actually that person saying it, nor is it necessarily their memory, belief or endorsement.

The permission to collect, the author's consent, the platform's terms and the rights to redistribute are all distinct issues. Replies to parents, and quoted posts, may belong to someone else even if the target account in the conversation is yours. You should keep some private record of where you got something, what the license or permission is, etc., along with your dataset.

## X-specific restriction

As of 24 September 2026, the [X Developer Agreement](https://docs.x.com/developer-terms/agreement) (section III.A(k)) does not permit the use of the X API or X Content to train or fine-tune foundation or frontier models. The [Developer Policy](https://docs.x.com/developer-terms/policy) has additional information regarding privacy, access and redistribution.

Do not assume that because something is posted publicly, or the author has consented, or you are not an official collector, or it's an export or LoRA, that you are exempt. You should work out what the terms/permission are that apply to you before using anything derived from X. You may need to seek qualified advice to work out what is permitted under some agreement. Studio cannot tell you whether you have permission.

The collector in question is using twscrape (https://github.com/vladkens/twscrape), which is not an official client. Just because you can authenticate with it doesn't mean you'll get all the results you want, or that you're allowed to do whatever you want with them. Respect blocks, protected/deleted content, rate limits and other restrictions imposed on your account.

## Local input format

Studio will take a collector's CSV/JSONL file, but not a pasted in profile URL, nor an arbitrary text file, nor a native X download archive. If you have something allowed to be imported, convert it to the schema; don't make up parents and call them observed.

Point `[paths].exports` in `studio.toml` to:

```text
all_posts.csv
reply_context/
  parents.jsonl
```

If `all_posts_with_context.csv` exists, it will be used instead. `parents.csv` is an alternative to the JSONL file. An empty `parents.csv` file is okay, but then the replies that couldn't be resolved won't be part of the canonical supervised data. There is also an optional `external_target_status.csv` file that can be used to record the expected status of the profiles.

| Field | Meaning |
|---|---|
| `id` | Unique string post ID |
| `username` | Author handle/profile |
| `date` | ISO timestamp, preferably consistent UTC |
| `kind` | `tweet`, `reply`, or quote metadata |
| `text` | Original authored text |
| `conversation_id` | Shared observed conversation ID |
| `in_reply_to_tweet_id` | Direct parent's ID, empty for standalone |
| `in_reply_to_username` | Parent author |
| `quoted_tweet_id` | Quoted source ID |
| `url` | Source URL, if any |
| `photos`, `videos`, `animated_gifs`, `links` | JSON arrays; `[]` when absent |

The parents use those same fields. To give an example of what an invented exchange might look like:

```csv
id,username,date,kind,text,conversation_id,in_reply_to_tweet_id,in_reply_to_username
2,demo_author,2026-01-01T12:01:00Z,reply,I write down the steps first.,1,1,demo_reader
```

```json
{"id":"1","username":"demo_reader","date":"2026-01-01T12:00:00Z","kind":"tweet","text":"How do you start a difficult project?","conversation_id":"1"}
```

You can't train on just these two synthetic records. You should use many more, and look at how they are split up. `studio demo` gives you a deterministic way to train on a sample set.

## Retention and sharing

Do not include in the source release any exports, revisions, backups, passwords/credentials, or adapters. Renaming the handles does not anonymize the text/metadata. Look over the logs/traces before sharing them.

When removing something, one must also consider whether it has been exported, revised, backed up, cached, used to create a checkpoint, or used to train an adapter. Just deleting the CSV file will not remove its effects as it has been adapted/revised. You may need to retire the adapter or retrain.

The MIT license from Studio does not give you the right to redistribute someone else's posts or their model weights.
