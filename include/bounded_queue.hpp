// A thread-safe queue with a fixed capacity, used to pass frames between the
// pipeline's threads.
//
// Why bounded: if the detector is slower than the camera, an unbounded queue
// would grow without limit and every frame would arrive later and later. A
// bounded queue forces a decision when it is full:
//   Block       the producer waits. Nothing is lost. Right for a video file.
//   DropOldest  the oldest waiting frame is thrown away to make room. Right
//               for a live camera, where a fresh frame is worth more than a stale one.
#pragma once
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <utility>

template <typename T>
class BoundedQueue {
public:
    enum class Overflow { Block, DropOldest };

    BoundedQueue(std::size_t capacity, Overflow policy) : capacity_(capacity), policy_(policy) {}

    // Adds an item. Returns false if the queue has been closed.
    bool push(T item) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (policy_ == Overflow::Block) {
            // wait() releases the lock while sleeping and re-checks the condition
            // on every wake-up, which also guards against spurious wake-ups.
            not_full_.wait(lock, [&] { return closed_ || items_.size() < capacity_; });
        }
        if (closed_) return false;
        if (items_.size() >= capacity_) {  // only reachable with DropOldest
            items_.pop_front();
            ++dropped_;
        }
        items_.push_back(std::move(item));
        lock.unlock();          // unlock before notifying so the woken thread can take the lock at once
        not_empty_.notify_one();
        return true;
    }

    // Removes and returns the oldest item, waiting if there is none.
    // Returns std::nullopt once the queue is closed and empty.
    std::optional<T> pop() {
        std::unique_lock<std::mutex> lock(mutex_);
        not_empty_.wait(lock, [&] { return closed_ || !items_.empty(); });
        if (items_.empty()) return std::nullopt;
        T item = std::move(items_.front());
        items_.pop_front();
        lock.unlock();
        not_full_.notify_one();
        return item;
    }

    // No more items will be accepted. Waiting threads wake up; items already
    // queued can still be popped.
    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }
        not_empty_.notify_all();
        not_full_.notify_all();
    }

    std::size_t dropped() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return dropped_;
    }
    std::size_t size() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return items_.size();
    }

private:
    const std::size_t capacity_;
    const Overflow policy_;
    mutable std::mutex mutex_;
    std::condition_variable not_empty_, not_full_;
    std::deque<T> items_;
    std::size_t dropped_ = 0;
    bool closed_ = false;
};
