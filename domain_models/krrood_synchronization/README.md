# krrood_synchronization

Streams of messages that keep copies of a model in different processes in step. It does
not depend on any model in particular, and only `krrood_synchronization.ros` depends on
ROS.

- `krrood_synchronization.messages`: `Sender`, the node of a process that sends messages;
  `MessageOrigin`, a sender together with the model whose changes it publishes;
  `StreamPosition`, where a message sits in the stream of its publisher; `Message`,
  the base of every message of a stream; and `ReceivedMessage`, a message as it arrived,
  with its position read and the rest still JSON.
- `krrood_synchronization.stream_participants`: `StreamPublisher`, which numbers the
  messages it publishes; `StreamReceiver`, which remembers per publisher how far it
  received and applied that stream, which messages were lost and which message it could
  not apply; `StreamParticipant`, which does both and knows which positions its copy
  contains; `ReceivingParticipant`, a participant that is handed the messages of the
  other copies of its model; and `HeldBackMessages`, which holds received messages back until the
  participants of the process caught up with the positions of other streams a message
  requires (`Message.required_positions`).
- `krrood_synchronization.exceptions`: `DivergedFromPublisherError`, raised for a message
  that could not be applied.
- `krrood_synchronization.ros.topic_connection`: `TopicConnection`, a process's connection
  to one ROS 2 topic. It sends messages as JSON, waits until the topic reaches its
  subscribers, and hands every arriving message to its subclass, warning about lost
  messages and logging one that cannot be applied. `SharedTopicConnection` is a
  connection the participants of a process share for a topic carrying the messages of
  several models: it hands each message to the `ReceivingParticipant` keeping a copy of
  the model the message names.
- `krrood_synchronization.ros.topic_synchronizer`: `TopicSynchronizer`, a connection
  that carries the stream of one copy of a model over a topic of its own and hands the
  messages of the other copies to its subclass.

`krrood_synchronization.ros` needs `rclpy` and `std_msgs`, which come with a ROS 2
installation and are therefore not dependencies of this package.
