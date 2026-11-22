# LocalAiNewsDigestEngine

Project Description
The previous final year project produced an Android news reader that reads news articles aloud using text-to-speech (TTS), providing an audio-player-like experience. It uses commercial AI services to translate, summarize, and clean up articles. The project was completed successfully, but day-to-day use has exposed two practical problems:
•	Free-tier limits. Relying on the free tier of a commercial AI service means running out of tokens or quota, and the service terms can change or disappear at any time.
•	Truncation of large inputs. When the user wants a summary of all the articles for a whole day, including articles from different news sources covering the same story, the combined text is far too long. The free tier truncates it, so the summary silently omits many of the articles.
This project addresses both problems by moving the AI processing off commercial services and onto the user’s own laptop. The student will build a local “news digest engine” that runs a lightweight open-weight language model (for example Qwen2.5 7B, or a smaller model such as Qwen2.5 3B) on a typical laptop, with no per-token cost and no quota. Because a small model has a limited context window, the engine will include a preprocessing pipeline that surveys all the day’s articles and clusters those on related topics together, so that long inputs can be processed in manageable, well-organized pieces without losing any article.
The student may also explore alternative model combinations. For example, a dedicated translation model such as NLLB-200 Distilled 600M could handle translation, leaving a smaller model such as Qwen2.5 3B to do only summarization, which may give better quality and speed than a single larger model doing both jobs. Comparing such configurations is an explicit part of the project.
Personalization is central to the project. The user must be able to say what they do and do not want to hear about, including nuanced preferences such as “I am not interested in sports, unless a sports figure is involved in something non-sports, such as a crime.” The engine should also run automatically, at times the user chooses, and keep track of what it has already processed so that work is never repeated. The reader app, in turn, keeps track of what has been read and what has not.
The laptop and the phone will communicate through files placed in Google Drive: the laptop writes the processed output to a Drive folder, and the phone app (signed in with the same Google account) picks it up and reads it aloud. As in the completed project, the system must handle both news sources that publish machine-readable feeds and news websites that offer only ordinary web pages.

Project Objectives
The student will design, build, and evaluate a local AI processing pipeline and integrate its output with the existing Android news reader. Key objectives include:
1. Local AI Engine on the Laptop
•	Set up and run a lightweight open-weight LLM locally (e.g., Qwen2.5 7B or 3B, quantized) using a runtime such as Ollama or llama.cpp, on a laptop with modest hardware (CPU-only, or a small GPU).
•	Implement article summarization with a user-specified target length (e.g., 300 or 500 words) and article cleanup (removing advertisements, “related news,” “subscribe” prompts, links to other articles, and other non-article content).
•	Evaluate alternative model configurations: a single general model versus a separate translation model (e.g., NLLB-200 Distilled 600M) plus a smaller summarization model (e.g., Qwen2.5 3B). Compare them on summary quality, translation quality, faithfulness to the source, speed, and memory use, and recommend a default configuration.
•	Design the engine so that models are configurable and can be swapped without code changes.
2. Article Collection from Feeds and Ordinary Websites
•	Fetch new articles from news sources that publish feeds, as in the completed project.
•	Like the original app, it should be able to handle the cookies for sites with login and scripts that the news sites might run to load the full article, including sites that require a delay for the scripts to finish running before text extraction.
•	Extract the relevant article text from each page, handling JavaScript-heavy sites where necessary, and detect pages that fail to load or return the wrong content.
•	Handle sites that require the user to have a subscription, like the New York Times and MalaysiaKini.
•	Remove duplicate articles (the same article from multiple sources or repeated fetches).
3. Preprocessing and Topic Clustering
•	Add a preprocessing step that surveys all collected articles for the day and groups articles on the same or related topics, even when they come from different news sources and possibly in different languages (e.g., English, Malay, Chinese).
•	Investigate suitable clustering techniques, such as text embeddings from a small multilingual embedding model combined with a clustering algorithm, compared with simpler baselines such as TF-IDF, and evaluate the quality of the resulting clusters.
•	Use the clusters to organize processing: articles in the same cluster are summarized together into one consolidated, de-duplicated summary that retains the distinct points from each source.
•	Handle inputs larger than the model’s context window (for example by hierarchical, “summarize then summarize the summaries” processing) so that no article is silently dropped, which is the failure of the commercial free tier that motivates this project.
4. Per-Source Handling Options
Some sources are specialized, and the user may not want them summarized or mixed with other content. The user must be able to assign each source (feed or configured website) one of the following treatments:
•	Summarize: the source’s articles are summarized, and in full-day mode they take part in clustering.
•	Clean only: the article text is extracted and cleaned (advertisements, links to other articles, and other extra material removed) but not summarized.
•	Keep separate: the source is excluded from summarization and clustering, and its articles are kept apart and included in full in the output.
These settings apply in both processing modes below and must be easy to change by the user.
5. Two Processing Modes
•	Individual article mode: each article is processed on its own (summarized or cleaned according to its source’s setting), with no clustering.
•	Full-day digest mode: all of the day’s articles are collected, clustered by topic, and summarized into a single organized daily digest. Sources marked “Keep separate” are included in full, outside the clusters. The digest should identify which source articles each summary is based on.
6. User Customization of Topics and Interests
•	Let the user describe their interests and non-interests in plain language, and apply those preferences when deciding which articles to include, skip, or emphasize, in both processing modes.
•	Support conditional rules, not just simple keyword blocking. For example, “skip sports, unless a sports figure is involved in something non-sports such as a crime or a business deal” should exclude match reports and results but still include an athlete’s arrest. Other examples: “always include anything about my city,” or “only brief mentions of celebrity news.”
•	Investigate how best to implement this, for example by combining the clustering stage with a lightweight classification step by the local model, and evaluate how accurately the rules are followed on real articles.
•	Make the rules easy to view, edit, test (showing which rule caused an article to be included or excluded), and refine over time, so that the user can trust what has been left out.
•	Let the user set preferences such as preferred summary length and per-topic detail level, and keep all settings in a configuration the user can back up and move between laptops.
7. Automatic and Scheduled Generation
•	Trigger data generation automatically, with no manual action, at user-settable times of day. The default is shortly after midnight, but the user can set one or several times per day (for example 00:30, 06:00, and 17:00), and can also start a run manually.
•	Cope with the laptop being off or asleep at the scheduled time (for example by catching up when it next wakes), and avoid overlapping runs.
•	Keep persistent records of every article already collected and processed, so that each run handles only new or changed articles and never repeats work that has already been done. Interrupted runs must resume without loss and without reprocessing completed items. A summary should be regenerated only when the underlying settings (for example summary length or model) change, or when the user explicitly requests it.
•	For multiple runs in one day, update the day’s digest incrementally, rather than rebuilding it from scratch.
8. Laptop-to-Phone Delivery via Google Drive
•	The laptop writes its output (cleaned articles, summaries, and the daily digest) as files into a designated Google Drive folder, together with a manifest describing the contents. This works as long as the same Google account is signed in on the laptop and on the phone.
•	Extend the Android app to read this folder, list the available digests and articles, and present and read them aloud using the existing TTS features, including summary-versus-full-article toggling.
•	Define a simple, robust file format and naming scheme that allows the laptop and phone to stay in step without direct network connections between them, and that tolerates delayed syncing and partially uploaded files.
•	Make sure that when the phone is connected to a Bluetooth system, such as a car or a headset, the play, pause, next, and previous buttons all work as expected (next and previous move to the next or previous article or digest item), including when the screen is locked, the app is in the background, or audio focus has been taken by another app and then returned.
9. Read / Unread Tracking in the Reader
•	The reader app keeps track of which articles and digests have been read (or listened to) and which have not, and clearly shows the status in the lists.
•	Allow the user to mark items as read or unread manually, filter lists to show only unread items, and resume a partly read article or digest where playback stopped.
•	Keep the read state across app restarts and when new files arrive from the laptop, and consider whether it should also be synchronized back through Google Drive so that the laptop can take it into account (for example, not including already-read items again in a later run on the same day).
10. Usability and Reliability
•	Provide a simple interface on the laptop (a local web interface or desktop application) for managing sources, per-source options, topic rules, schedules, summary length, and manual runs, with progress reporting and clear error messages.
•	Handle failures gracefully: unreachable sites, pages that return the wrong content, model errors, and interrupted runs should not lose work that has already been completed.
11. Evaluation
•	Build a test set of real news articles from multiple sources and languages, and measure summary quality (for example by human rating and by checking for omissions and unsupported statements), clustering quality, accuracy of the topic rules, processing time, and memory usage on typical laptop hardware.
•	Compare the local pipeline against the commercial free-tier approach from the previous project, particularly on full-day inputs, and document the trade-offs.

Project Scope
The scope of this project covers both system design and experimental evaluation. The student will:
•	Set up and compare local AI models for summarization, cleanup, and translation, and select a configuration suited to ordinary laptop hardware.
•	Build the collection pipeline for feed-based sources and ordinary news websites, with article extraction and de-duplication.
•	Design and implement the preprocessing and topic-clustering stage, and the handling of long inputs for full-day digests.
•	Implement the per-source options, the two processing modes, and the user-defined topic rules.
•	Implement scheduled generation and persistent tracking of processed articles.
•	Implement Google Drive-based delivery and extend the Android app to consume the output and track read and unread items.
•	Test and evaluate the system on real news data and on at least one typical laptop configuration.
Training or fine-tuning new models is outside the scope; the project uses existing open-weight models. Building the existing app’s core features (article reading and TTS playback) from scratch is also outside the scope, as the project builds on the completed application.
Deliverables will include:
•	A working local digest engine for the laptop implementing the features above.
•	An updated Android app (APK) that retrieves and reads the processed output from Google Drive and tracks read and unread items.
•	The complete source code for both the laptop engine and the Android app, together with all build files and configuration needed to rebuild everything from scratch (for example Gradle files for the app and dependency and setup files for the laptop engine), and instructions for obtaining the models used.
•	A detailed report describing the system design, model comparison, clustering approach, topic-rule handling, and evaluation methodology and results.
•	Documentation suitable for installation, use, future maintenance, and further development.