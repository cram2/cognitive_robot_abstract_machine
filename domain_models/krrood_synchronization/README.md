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
  contains; and `HeldBackMessages`, which holds received messages back until the
  participants of the process caught up with the positions of other streams a message
  requires (`Message.required_positions`).
- `krrood_synchronization.exceptions`: `DivergedFromPublisherError`, raised for a message
  that could not be applied.
- `krrood_synchronization.ros.topic_synchronizer`: `TopicSynchronizer`, which carries the
  stream of one copy of a model over a ROS 2 topic and hands the messages of the other
  copies to its subclass. It needs `rclpy` and `std_msgs`, which come with a ROS 2
  installation and are therefore not dependencies of this package.
